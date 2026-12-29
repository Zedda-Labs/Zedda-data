"""
Distributed & In-Memory Rate Limiter + Trusted Proxy IP Extraction (INFRA-07).
"""

import asyncio
from collections import OrderedDict, deque
import hashlib
import ipaddress
import logging
import math
import threading
import time
from typing import Optional
from fastapi import Request

from config import settings

logger = logging.getLogger("autosage.rate_limit")

_MAX_MEMORY_BUCKETS = 10000
_INMEM_LOCK = threading.Lock()
_INMEM_WINDOWS: "OrderedDict[str, deque[float]]" = OrderedDict()
_LOGIN_FAILURE_WINDOWS: "OrderedDict[str, deque[float]]" = OrderedDict()

_REDIS_LOCK = threading.Lock()
_REDIS_POOL = None
_REDIS_CLIENT = None
_REDIS_URL_CACHED: Optional[str] = None

_INCR_EXPIRE_LUA = """
local current = redis.call("INCR", KEYS[1])
if current == 1 then
    redis.call("EXPIRE", KEYS[1], tonumber(ARGV[1]))
end
local ttl = redis.call("TTL", KEYS[1])
return {current, ttl}
"""


class RateLimitBackendUnavailable(RuntimeError):
    """Raised when distributed rate limiting fails in strict production mode."""


def reset_rate_limit_state() -> None:
    """Clear in-memory buckets and cached async Redis rate-limiter client (for tests)."""
    global _REDIS_POOL, _REDIS_CLIENT, _REDIS_URL_CACHED
    with _INMEM_LOCK:
        _INMEM_WINDOWS.clear()
        _LOGIN_FAILURE_WINDOWS.clear()
    with _REDIS_LOCK:
        _REDIS_CLIENT = None
        _REDIS_POOL = None
        _REDIS_URL_CACHED = None


def _parse_trusted_networks() -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in settings.trusted_proxy_ips_list:
        try:
            nets.append(ipaddress.ip_network(raw, strict=False))
        except ValueError:
            logger.warning("Ignoring invalid TRUSTED_PROXY_IPS entry: %r", raw)
    return nets


def is_trusted_proxy(host: Optional[str]) -> bool:
    if not host:
        return False
    try:
        ip_obj = ipaddress.ip_address(host.strip())
    except ValueError:
        return False
    return any(ip_obj in net for net in _parse_trusted_networks())


def extract_client_ip(request: Request) -> str:
    """Extract client IP safely, trusting forwarded headers only from configured trusted proxies."""
    peer_host = request.client.host if request.client else "unknown"
    if not is_trusted_proxy(peer_host):
        return peer_host or "unknown"

    trusted_nets = _parse_trusted_networks()
    xff = request.headers.get("x-forwarded-for") or ""
    if xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        # Walk right-to-left skipping configured trusted proxy hops
        for hop in reversed(parts):
            try:
                ip_obj = ipaddress.ip_address(hop)
            except ValueError:
                continue
            if not any(ip_obj in net for net in trusted_nets):
                return str(ip_obj)
        if parts:
            return parts[0]

    x_real_ip = (request.headers.get("x-real-ip") or "").strip()
    if x_real_ip:
        try:
            return str(ipaddress.ip_address(x_real_ip))
        except ValueError:
            pass
    return peer_host or "unknown"


def is_https_request(request: Request) -> bool:
    """Determine whether the client connection is HTTPS (only honoring X-Forwarded-Proto from trusted proxies)."""
    if (request.url.scheme or "").lower() == "https":
        return True
    peer_host = request.client.host if request.client else None
    if is_trusted_proxy(peer_host):
        proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        return proto == "https"
    return False


def _classify_route_bucket(request: Request) -> Optional[tuple[str, int]]:
    path = request.url.path.rstrip("/") or "/"
    method = request.method.upper()

    if path in ("/health", "/metrics") or not path.startswith("/api/"):
        return None

    if path in (
        "/api/v1/auth/login",
        "/api/v1/auth/register",
        "/api/v1/auth/api-key/rotate",
        "/api/v1/auth/orgs/invitations/accept",
        "/api/v1/auth/refresh",
    ) and method == "POST":
        return ("auth", max(1, int(settings.RATE_LIMIT_AUTH_PER_MINUTE)))

    if (
        path.startswith("/api/v1/predict")
        or path.startswith("/api/v1/inference/predict")
        or path.startswith("/api/v1/vision/predict")
    ) and method == "POST":
        return ("predict", max(1, int(settings.RATE_LIMIT_PREDICT_PER_MINUTE)))

    if path.startswith("/api/v1/llm/") and method in ("POST", "PUT", "PATCH", "DELETE"):
        return ("llm", max(1, int(settings.RATE_LIMIT_LLM_PER_MINUTE)))

    return ("general", max(1, int(settings.RATE_LIMIT_GENERAL_PER_MINUTE)))


def _build_subject_key(request: Request, bucket_name: str, client_ip: str) -> str:
    auth_hdr = (request.headers.get("authorization") or "").strip()
    api_key_hdr = (request.headers.get("x-api-key") or "").strip()
    raw_cred = auth_hdr or api_key_hdr
    if raw_cred:
        digest = hashlib.sha256(raw_cred.encode("utf-8")).hexdigest()[:16]
        return f"rl:{bucket_name}:cred:{digest}"
    return f"rl:{bucket_name}:ip:{client_ip}"


def _check_inmemory_limit(key: str, limit: int, window_seconds: int = 60) -> tuple[bool, int, int]:
    now = time.monotonic()
    cutoff = now - window_seconds
    with _INMEM_LOCK:
        dq = _INMEM_WINDOWS.get(key)
        if dq is None:
            if len(_INMEM_WINDOWS) >= _MAX_MEMORY_BUCKETS:
                _INMEM_WINDOWS.popitem(last=False)
            dq = deque()
            _INMEM_WINDOWS[key] = dq
        else:
            _INMEM_WINDOWS.move_to_end(key)

        while dq and dq[0] <= cutoff:
            dq.popleft()

        if len(dq) >= limit:
            retry_after = max(1, int(math.ceil(dq[0] + window_seconds - now)))
            return False, 0, retry_after

        dq.append(now)
        remaining = max(0, limit - len(dq))
        return True, remaining, window_seconds


def _get_async_redis_client():
    import redis.asyncio as aioredis

    global _REDIS_POOL, _REDIS_CLIENT, _REDIS_URL_CACHED
    url = settings.REDIS_URL
    with _REDIS_LOCK:
        if _REDIS_CLIENT is None or _REDIS_URL_CACHED != url:
            _REDIS_POOL = aioredis.ConnectionPool.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            _REDIS_CLIENT = aioredis.Redis(connection_pool=_REDIS_POOL)
            _REDIS_URL_CACHED = url
        return _REDIS_CLIENT


async def _check_redis_limit(key: str, limit: int, window_seconds: int = 60) -> tuple[bool, int, int]:
    client = _get_async_redis_client()
    window_slot = int(time.time() // window_seconds)
    redis_key = f"{key}:{window_slot}"
    res = await client.eval(_INCR_EXPIRE_LUA, 1, redis_key, window_seconds + 2)
    count = int(res[0])
    ttl = max(1, int(res[1])) if res[1] is not None and int(res[1]) > 0 else window_seconds
    if count > limit:
        return False, 0, ttl
    return True, max(0, limit - count), ttl


async def check_rate_limit(request: Request) -> Optional[dict[str, int]]:
    """Enforce rate limiting for the request; returns metadata dict or raises RateLimitBackendUnavailable."""
    if not settings.RATE_LIMIT_ENABLED:
        return None
    classified = _classify_route_bucket(request)
    if classified is None:
        return None

    bucket_name, limit = classified
    client_ip = extract_client_ip(request)
    key = _build_subject_key(request, bucket_name, client_ip)
    use_redis = (settings.WORKER_MODE or "").strip().lower() == "redis"

    if use_redis:
        try:
            allowed, remaining, reset_s = await _check_redis_limit(key, limit, 60)
            return {
                "allowed": int(allowed),
                "limit": limit,
                "remaining": remaining,
                "reset": reset_s,
            }
        except Exception as exc:
            if settings.is_production and settings.RATE_LIMIT_FAIL_CLOSED_IN_PROD:
                logger.error("Distributed rate limiter Redis failure in production (fail-closed): %s", exc)
                raise RateLimitBackendUnavailable("Rate limit backend unavailable") from exc
            logger.warning("Distributed rate limiter unavailable (%s); using local fallback in non-strict mode", exc)

    allowed, remaining, reset_s = _check_inmemory_limit(key, limit, 60)
    return {
        "allowed": int(allowed),
        "limit": limit,
        "remaining": remaining,
        "reset": reset_s,
    }


def _login_failure_key(request: Request, email: str) -> str:
    ip = extract_client_ip(request)
    email_digest = hashlib.sha256((email or "").strip().lower().encode("utf-8")).hexdigest()[:16]
    return f"login_fail:{ip}:{email_digest}"


def check_login_failure_throttle(request: Request, email: str, window_seconds: int = 300) -> Optional[int]:
    """Return retry-after seconds if (client_ip, email) exceeded failed login allowance."""
    limit = max(1, int(getattr(settings, "RATE_LIMIT_LOGIN_FAILURES_PER_IP_EMAIL", 5)))
    key = _login_failure_key(request, email)
    now = time.monotonic()
    cutoff = now - window_seconds
    with _INMEM_LOCK:
        dq = _LOGIN_FAILURE_WINDOWS.get(key)
        if not dq:
            return None
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= limit:
            return max(1, int(math.ceil(dq[0] + window_seconds - now)))
        return None


def record_login_failure(request: Request, email: str, window_seconds: int = 300) -> None:
    key = _login_failure_key(request, email)
    now = time.monotonic()
    cutoff = now - window_seconds
    with _INMEM_LOCK:
        dq = _LOGIN_FAILURE_WINDOWS.get(key)
        if dq is None:
            if len(_LOGIN_FAILURE_WINDOWS) >= _MAX_MEMORY_BUCKETS:
                _LOGIN_FAILURE_WINDOWS.popitem(last=False)
            dq = deque()
            _LOGIN_FAILURE_WINDOWS[key] = dq
        else:
            _LOGIN_FAILURE_WINDOWS.move_to_end(key)
        while dq and dq[0] <= cutoff:
            dq.popleft()
        dq.append(now)


def clear_login_failures(request: Request, email: str) -> None:
    key = _login_failure_key(request, email)
    with _INMEM_LOCK:
        _LOGIN_FAILURE_WINDOWS.pop(key, None)
