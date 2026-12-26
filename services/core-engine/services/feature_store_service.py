"""
AutoSage Core Engine — Sub-5ms Redis Online Feature Store Service (Phase C)
Materializes entity feature vectors from Datasets / Federated Joins into Redis Hashes
(`fs:v1:{view_id}:{entity_id}`) for low-latency serving hydration, with an automatic
in-process TTL cache fallback and fast circuit-breaker when Redis is offline.
"""

import asyncio
import inspect
import json
import logging
import threading
import time
import weakref
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import polars as pl
import redis
import redis.asyncio as aioredis

from config import settings

logger = logging.getLogger("autosage.feature_store")

_KEY_PREFIX = "fs:v1"
_CIRCUIT_COOLDOWN_SEC = 15.0

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENT: Optional[redis.Redis] = None
_CACHED_URL: str = ""
_CIRCUIT_DOWN_UNTIL: float = 0.0
_REDIS_OVERRIDE: Optional[redis.Redis] = None

_FS_MEMORY_MAX_VIEWS = 256
_FS_MEMORY_MAX_ENTITIES_PER_VIEW = 50000
_FS_MEMORY_SWEEP_INTERVAL_SEC = 30.0
_LAST_MEMORY_SWEEP = 0.0

# Thread-safe bounded LRU+TTL local fallback: {view_id: OrderedDict({entity_id: (expires_monotonic, features_dict)})}
_MEMORY_LOCK = threading.Lock()
_MEMORY_STORE: "OrderedDict[str, OrderedDict[str, Tuple[float, Dict[str, Any]]]]" = OrderedDict()


def _sweep_expired_memory_locked(now: float, *, force: bool = False) -> None:
    """Purge expired in-memory entities and empty views while holding _MEMORY_LOCK."""
    global _LAST_MEMORY_SWEEP
    if not force and (now - _LAST_MEMORY_SWEEP) < _FS_MEMORY_SWEEP_INTERVAL_SEC:
        return
    _LAST_MEMORY_SWEEP = now
    empty_views: list[str] = []
    for vid, vmap in list(_MEMORY_STORE.items()):
        expired_eids = [eid for eid, (exp, _) in vmap.items() if exp < now]
        for eid in expired_eids:
            del vmap[eid]
        if not vmap:
            empty_views.append(vid)
    for vid in empty_views:
        _MEMORY_STORE.pop(vid, None)
_ASYNC_CLIENTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Tuple[str, aioredis.Redis]]" = (
    weakref.WeakKeyDictionary()
)


def set_redis_client_override(client: Optional[redis.Redis]) -> None:
    """Test hook allowing deterministic Redis wire testing (e.g., fakeredis.FakeRedis)."""
    global _REDIS_OVERRIDE, _CIRCUIT_DOWN_UNTIL
    with _CLIENT_LOCK:
        _REDIS_OVERRIDE = client
        _CIRCUIT_DOWN_UNTIL = 0.0


def reset_local_cache() -> None:
    """Clear in-process fallback cache and circuit-breaker state."""
    global _CACHED_CLIENT, _CACHED_URL, _CIRCUIT_DOWN_UNTIL
    with _CLIENT_LOCK:
        _CACHED_CLIENT = None
        _CACHED_URL = ""
        _CIRCUIT_DOWN_UNTIL = 0.0
    with _MEMORY_LOCK:
        _MEMORY_STORE.clear()


def _get_redis_client() -> Optional[redis.Redis]:
    """Return a healthy Redis client or None quickly without stalling when Redis is offline."""
    global _CACHED_CLIENT, _CACHED_URL, _CIRCUIT_DOWN_UNTIL

    with _CLIENT_LOCK:
        if _REDIS_OVERRIDE is not None:
            return _REDIS_OVERRIDE

        url = (settings.REDIS_URL or "").strip()
        if not url:
            return None

        now = time.monotonic()
        if now < _CIRCUIT_DOWN_UNTIL:
            return None

        if _CACHED_CLIENT is not None and _CACHED_URL == url:
            return _CACHED_CLIENT

        try:
            client = redis.Redis.from_url(
                url,
                socket_connect_timeout=0.35,
                socket_timeout=0.35,
                decode_responses=True,
            )
            client.ping()
            _CACHED_CLIENT = client
            _CACHED_URL = url
            _CIRCUIT_DOWN_UNTIL = 0.0
            return client
        except Exception as e:
            logger.debug(f"Redis Feature Store unavailable at {url} ({e}); falling back to in-memory TTL store")
            _CACHED_CLIENT = None
            _CACHED_URL = ""
            _CIRCUIT_DOWN_UNTIL = now + _CIRCUIT_COOLDOWN_SEC
            return None


def _mark_redis_down() -> None:
    global _CACHED_CLIENT, _CIRCUIT_DOWN_UNTIL
    with _CLIENT_LOCK:
        if _REDIS_OVERRIDE is not None:
            return
        _CACHED_CLIENT = None
        _CIRCUIT_DOWN_UNTIL = time.monotonic() + _CIRCUIT_COOLDOWN_SEC


def _redis_key(view_id: str, entity_id: str) -> str:
    return f"{_KEY_PREFIX}:{view_id}:{entity_id}"


def _coerce_scalar(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float) and (val != val):
        return None
    if isinstance(val, (str, int, float, bool)):
        return val
    return str(val)


def feature_store_health() -> Dict[str, Any]:
    """Report current live Online Feature Store backend status cleanly."""
    client = _get_redis_client()
    with _MEMORY_LOCK:
        mem_entities = sum(len(v) for v in _MEMORY_STORE.values())
    if client is not None:
        return {"backend": "redis", "connected": True, "memory_entities": mem_entities}
    return {"backend": "memory_fallback", "connected": False, "memory_entities": mem_entities}


def sync_dataframe_to_feature_store(
    view_id: str,
    df: pl.DataFrame,
    *,
    entity_key: str,
    feature_columns: Optional[List[str]] = None,
    ttl_seconds: int = 86400,
    max_rows: int = 50000,
) -> Dict[str, Any]:
    """Sync entity rows from a Polars DataFrame into Redis Hashes (batched pipeline) or memory fallback."""
    if entity_key not in df.columns:
        raise ValueError(f"Entity key column '{entity_key}' not found in dataset columns")

    cols = list(feature_columns) if feature_columns else [c for c in df.columns if c != entity_key]
    if not cols:
        raise ValueError("At least one feature column is required alongside entity_key")
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"Feature column '{c}' not found in dataset")

    bounded = (
        df.select([entity_key] + cols)
        .filter(pl.col(entity_key).is_not_null())
        .head(max(1, int(max_rows)))
    )

    records = bounded.to_dicts()
    ttl = max(60, int(ttl_seconds or 86400))
    t0 = time.perf_counter()

    client = _get_redis_client()
    if client is not None:
        try:
            synced = 0
            chunk_size = 500
            for start in range(0, len(records), chunk_size):
                chunk = records[start : start + chunk_size]
                pipe = client.pipeline(transaction=False)
                for row in chunk:
                    raw_eid = row.get(entity_key)
                    if raw_eid is None:
                        continue
                    eid = str(_coerce_scalar(raw_eid)).strip()
                    if not eid:
                        continue
                    encoded = {c: json.dumps(_coerce_scalar(row.get(c))) for c in cols}
                    rkey = _redis_key(view_id, eid)
                    pipe.hset(rkey, mapping=encoded)
                    pipe.expire(rkey, ttl)
                    synced += 1
                pipe.execute()

            return {
                "synced_rows": synced,
                "feature_columns": cols,
                "ttl_seconds": ttl,
                "backend": "redis",
                "sync_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as e:
            logger.warning(f"Redis pipeline write failed ({e}); writing to in-memory TTL store")
            _mark_redis_down()

    now = time.monotonic()
    expires_at = now + ttl
    bucket: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
    for row in records:
        raw_eid = row.get(entity_key)
        if raw_eid is None:
            continue
        eid = str(_coerce_scalar(raw_eid)).strip()
        if not eid:
            continue
        bucket[eid] = (expires_at, {c: _coerce_scalar(row.get(c)) for c in cols})
        if len(bucket) > _FS_MEMORY_MAX_ENTITIES_PER_VIEW:
            bucket.popitem(last=False)

    with _MEMORY_LOCK:
        _sweep_expired_memory_locked(now, force=False)
        _MEMORY_STORE[view_id] = bucket
        _MEMORY_STORE.move_to_end(view_id)
        while len(_MEMORY_STORE) > _FS_MEMORY_MAX_VIEWS:
            _MEMORY_STORE.popitem(last=False)

    return {
        "synced_rows": len(bucket),
        "feature_columns": cols,
        "ttl_seconds": ttl,
        "backend": "memory_fallback",
        "sync_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def get_entity_features(view_id: str, entity_id: str) -> Dict[str, Any]:
    """Perform sub-5ms online entity lookup returning decoded feature dict and exact measured latency."""
    eid = str(entity_id).strip()
    t0 = time.perf_counter()

    client = _get_redis_client()
    if client is not None:
        try:
            raw_map = client.hgetall(_redis_key(view_id, eid))
            lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if not raw_map:
                return {
                    "features": None,
                    "cache_hit": False,
                    "lookup_latency_ms": lookup_ms,
                    "backend": "redis",
                }
            decoded: Dict[str, Any] = {}
            for k, v in raw_map.items():
                try:
                    decoded[k] = json.loads(v)
                except Exception:
                    decoded[k] = v
            return {
                "features": decoded,
                "cache_hit": True,
                "lookup_latency_ms": lookup_ms,
                "backend": "redis",
            }
        except Exception as e:
            logger.warning(f"Redis HGETALL failed ({e}); checking in-memory TTL store")
            _mark_redis_down()

    now = time.monotonic()
    with _MEMORY_LOCK:
        _sweep_expired_memory_locked(now, force=False)
        view_map = _MEMORY_STORE.get(view_id)
        if not view_map:
            lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "features": None,
                "cache_hit": False,
                "lookup_latency_ms": lookup_ms,
                "backend": "memory_fallback",
            }
        entry = view_map.get(eid)
        if entry is None:
            lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "features": None,
                "cache_hit": False,
                "lookup_latency_ms": lookup_ms,
                "backend": "memory_fallback",
            }
        expires_at, feat_dict = entry
        if expires_at < now:
            del view_map[eid]
            if not view_map:
                _MEMORY_STORE.pop(view_id, None)
            lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "features": None,
                "cache_hit": False,
                "lookup_latency_ms": lookup_ms,
                "backend": "memory_fallback",
            }
        view_map.move_to_end(eid)
        _MEMORY_STORE.move_to_end(view_id)
        copied = dict(feat_dict)

    lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "features": copied,
        "cache_hit": True,
        "lookup_latency_ms": lookup_ms,
        "backend": "memory_fallback",
    }


def purge_feature_view(view_id: str) -> int:
    """Remove all cached entities belonging to a FeatureView cleanly."""
    removed = 0
    with _MEMORY_LOCK:
        bucket = _MEMORY_STORE.pop(view_id, None)
        if bucket:
            removed += len(bucket)

    client = _get_redis_client()
    if client is not None:
        try:
            pattern = f"{_KEY_PREFIX}:{view_id}:*"
            cursor = 0
            while True:
                cursor, keys = client.scan(cursor=cursor, match=pattern, count=500)
                if keys:
                    client.delete(*keys)
                    removed += len(keys)
                if cursor == 0:
                    break
        except Exception as e:
            logger.debug(f"Redis purge warning for {view_id}: {e}")
    return removed


async def _get_async_redis_client() -> Optional[aioredis.Redis]:
    """Return a non-blocking per-loop pooled async Redis client when configured and healthy."""
    url = (settings.REDIS_URL or "").strip()
    if not url:
        return None
    if time.monotonic() < _CIRCUIT_DOWN_UNTIL:
        return None
    loop = asyncio.get_running_loop()
    cached = _ASYNC_CLIENTS.get(loop)
    if cached is not None and cached[0] == url:
        return cached[1]
    try:
        client = aioredis.Redis.from_url(
            url,
            socket_connect_timeout=0.35,
            socket_timeout=0.35,
            decode_responses=True,
        )
        await client.ping()
        _ASYNC_CLIENTS[loop] = (url, client)
        return client
    except Exception as e:
        logger.debug("Async Redis Feature Store unavailable (%s); falling back to memory store", e)
        _mark_redis_down()
        return None


async def afeature_store_health() -> Dict[str, Any]:
    """Async non-blocking Feature Store health check safe for async FastAPI routes."""
    if _REDIS_OVERRIDE is not None:
        return await asyncio.to_thread(feature_store_health)
    client = await _get_async_redis_client()
    with _MEMORY_LOCK:
        mem_entities = sum(len(v) for v in _MEMORY_STORE.values())
    if client is not None:
        return {"backend": "redis", "connected": True, "memory_entities": mem_entities}
    return {"backend": "memory_fallback", "connected": False, "memory_entities": mem_entities}


async def aget_entity_features(view_id: str, entity_id: str) -> Dict[str, Any]:
    """Async non-blocking online entity lookup safe for async FastAPI routes."""
    if _REDIS_OVERRIDE is not None:
        if inspect.iscoroutinefunction(getattr(_REDIS_OVERRIDE, "hgetall", None)):
            raw_map = await _REDIS_OVERRIDE.hgetall(_redis_key(view_id, str(entity_id).strip()))
            decoded: Dict[str, Any] = {}
            for k, v in (raw_map or {}).items():
                try:
                    decoded[k] = json.loads(v)
                except Exception:
                    decoded[k] = v
            return {
                "features": decoded if raw_map else None,
                "cache_hit": bool(raw_map),
                "lookup_latency_ms": 0.1,
                "backend": "redis",
            }
        return await asyncio.to_thread(get_entity_features, view_id, entity_id)

    eid = str(entity_id).strip()
    t0 = time.perf_counter()
    client = await _get_async_redis_client()
    if client is not None:
        try:
            raw_map = await client.hgetall(_redis_key(view_id, eid))
            lookup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if not raw_map:
                return {
                    "features": None,
                    "cache_hit": False,
                    "lookup_latency_ms": lookup_ms,
                    "backend": "redis",
                }
            decoded = {}
            for k, v in raw_map.items():
                try:
                    decoded[k] = json.loads(v)
                except Exception:
                    decoded[k] = v
            return {
                "features": decoded,
                "cache_hit": True,
                "lookup_latency_ms": lookup_ms,
                "backend": "redis",
            }
        except Exception as e:
            logger.warning("Async Redis HGETALL failed (%s); falling back to memory TTL store", e)
            _mark_redis_down()

    return await asyncio.to_thread(get_entity_features, view_id, entity_id)
