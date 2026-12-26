"""
AutoSage ML Worker — Out-of-Process Async Redis Compute Queue & Scheduler Daemon (Task 3.4 / INFRA-05)
Consumes AutoML & Computer Vision training jobs reliably using async Redis BLMOVE + processing queue,
exponential backoff retries, dead-letter queue (DLQ), idempotency guards, and SIGTERM/SIGINT graceful shutdown.
"""

import asyncio
import json
import logging
import os
import pathlib
import re
import signal
import sys
import threading
import time
import uuid
from typing import Any, Optional
from urllib.parse import urlparse, urlunparse

# Allow importing shared ORM models, config, database, and services from core-engine
_HERE = pathlib.Path(__file__).resolve().parent
_CORE_DIR = _HERE.parent / "core-engine"
if _CORE_DIR.exists() and str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import redis  # noqa: E402
import redis.asyncio as aioredis  # noqa: E402
import database  # noqa: E402
from config import settings  # noqa: E402
from database import create_tables  # noqa: E402
from models.orm_models import TrainingRun, utc_now  # noqa: E402
from routers import training, vision  # noqa: E402
from services import scheduler_service  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("autosage.ml_worker")

QUEUE_KEY = "autosage:jobs:queue"
PROCESSING_KEY = "autosage:jobs:processing"
PROCESSING_META_KEY = "autosage:jobs:processing_meta"
RETRY_ZSET_KEY = "autosage:jobs:retry"
DLQ_KEY = "autosage:jobs:dlq"
COMPLETED_KEY_PREFIX = "autosage:jobs:done:"
COMPLETED_TTL_SECONDS = 86400

_SYNC_POOL_LOCK = threading.Lock()
_SYNC_POOL: Optional[redis.ConnectionPool] = None
_SYNC_POOL_URL: Optional[str] = None


def _get_sync_redis_client() -> redis.Redis:
    """Return a pooled synchronous Redis client for enqueue calls from FastAPI helpers."""
    global _SYNC_POOL, _SYNC_POOL_URL
    url = settings.REDIS_URL
    with _SYNC_POOL_LOCK:
        if _SYNC_POOL is None or _SYNC_POOL_URL != url:
            if _SYNC_POOL is not None:
                try:
                    _SYNC_POOL.disconnect()
                except Exception:
                    pass
            _SYNC_POOL = redis.ConnectionPool.from_url(
                url,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
                decode_responses=True,
            )
            _SYNC_POOL_URL = url
        return redis.Redis(connection_pool=_SYNC_POOL)


def close_sync_redis_pool() -> None:
    """Close and reset the shared synchronous enqueue Redis pool."""
    global _SYNC_POOL, _SYNC_POOL_URL
    with _SYNC_POOL_LOCK:
        if _SYNC_POOL is not None:
            try:
                _SYNC_POOL.disconnect()
            finally:
                _SYNC_POOL = None
                _SYNC_POOL_URL = None


def enqueue_training_job(payload: dict) -> bool:
    """Push a training/CV job envelope onto Redis queue using a pooled client."""
    envelope = dict(payload)
    envelope.setdefault("_job_id", str(envelope.get("run_id") or uuid.uuid4()))
    envelope.setdefault("_attempt", 0)
    envelope.setdefault("_enqueued_at", time.time())
    try:
        client = _get_sync_redis_client()
        client.rpush(QUEUE_KEY, json.dumps(envelope))
        return True
    except Exception as e:
        logger.warning(f"Redis enqueue unavailable ({e}); falling back to inline task")
        return False


async def process_job_payload(payload: dict) -> None:
    """Execute one dequeued tabular or vision training job."""
    job_type = payload.get("type")
    if job_type == "tabular_train":
        await training._execute_training_job(
            run_id=payload["run_id"],
            dataset_id=payload["dataset_id"],
            project_id=payload["project_id"],
            target_column=payload.get("target_column"),
            problem_type=payload["problem_type"],
            test_size=float(payload.get("test_size", 0.2)),
            cv_folds=int(payload.get("cv_folds", 5)),
            feature_columns=payload.get("feature_columns"),
            include_neural_network=bool(payload.get("include_neural_network", True)),
            dl_epochs=int(payload.get("dl_epochs", 20)),
            enable_optuna=bool(payload.get("enable_optuna", False)),
            optuna_trials=int(payload.get("optuna_trials", 8)),
            custom_config=payload.get("custom_config"),
        )
    elif job_type == "vision_train":
        await vision._execute_vision_training_job(
            run_id=payload["run_id"],
            dataset_id=payload["dataset_id"],
            project_id=payload["project_id"],
            epochs=int(payload.get("epochs", 12)),
            image_size=int(payload.get("image_size", 48)),
            learning_rate=float(payload.get("learning_rate", 0.003)),
            test_size=float(payload.get("test_size", 0.2)),
            architecture=payload.get("architecture", "compact_cnn"),
            pretrained=bool(payload.get("pretrained", True)),
            task_type=payload.get("task_type", "classification"),
        )
    else:
        raise ValueError(f"Unknown job type received by ml-worker: {job_type}")


def redact_url_credentials(url: str) -> str:
    """Redact userinfo passwords from connection URLs before writing startup logs."""
    raw = str(url or "")
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if parsed.password is not None or parsed.username is not None:
            host_port = parsed.hostname or ""
            if ":" in host_port and not host_port.startswith("["):
                host_port = f"[{host_port}]"
            if parsed.port is not None:
                host_port = f"{host_port}:{parsed.port}"
            user_part = f"{parsed.username}:***" if parsed.username else ":***"
            return urlunparse(parsed._replace(netloc=f"{user_part}@{host_port}"))
        return raw
    except Exception:
        return re.sub(r"://([^/@]+)@", "://***@", raw)


async def _is_job_already_completed(client: Any, payload: dict, job_id: str) -> bool:
    """Guard against duplicate execution using Redis completion markers and TrainingRun status."""
    done_marker = await client.get(f"{COMPLETED_KEY_PREFIX}{job_id}")
    if done_marker:
        return True

    run_id = payload.get("run_id")
    if run_id and payload.get("type") in ("tabular_train", "vision_train"):
        try:
            async with database.AsyncSessionLocal() as db:
                run = await db.get(TrainingRun, run_id)
                if run is not None and run.status == "completed":
                    await client.set(f"{COMPLETED_KEY_PREFIX}{job_id}", "1", ex=COMPLETED_TTL_SECONDS)
                    return True
        except Exception:
            pass
    return False


async def _mark_run_dead_letter_failed(payload: dict, error_msg: str) -> None:
    run_id = payload.get("run_id")
    if not run_id:
        return
    try:
        async with database.AsyncSessionLocal() as db:
            run = await db.get(TrainingRun, run_id)
            if run is not None and run.status != "completed":
                run.status = "failed"
                run.error_message = f"Dead-lettered after retries: {error_msg[:500]}"
                run.completed_at = utc_now()
                await db.commit()
    except Exception as exc:
        logger.warning("Failed marking TrainingRun %s failed after DLQ: %s", run_id, exc)


async def _ack_processing(client: Any, raw: str) -> None:
    await client.lrem(PROCESSING_KEY, 1, raw)
    await client.hdel(PROCESSING_META_KEY, raw)


async def _requeue_processing(client: Any, raw: str) -> None:
    """Move an interrupted processing item back to the front of QUEUE_KEY without losing it."""
    await client.lpush(QUEUE_KEY, raw)
    await _ack_processing(client, raw)


async def _send_to_dlq(client: Any, raw: str, payload: Optional[dict], error_msg: str, attempts: int) -> None:
    dlq_entry = {
        "payload": payload if payload is not None else raw,
        "_dead_letter": True,
        "_attempts": attempts,
        "_error": error_msg[:1000],
        "_failed_at": time.time(),
    }
    await client.rpush(DLQ_KEY, json.dumps(dlq_entry))
    await _ack_processing(client, raw)


async def promote_due_retries(client: Any, now_ts: Optional[float] = None) -> int:
    """Move retry-scheduled jobs whose delay has elapsed back onto the main queue."""
    now = time.time() if now_ts is None else now_ts
    due_items = await client.zrangebyscore(RETRY_ZSET_KEY, "-inf", now)
    promoted = 0
    for item_raw in due_items:
        removed = await client.zrem(RETRY_ZSET_KEY, item_raw)
        if removed:
            await client.rpush(QUEUE_KEY, item_raw)
            promoted += 1
    return promoted


async def recover_stale_jobs(
    client: Any,
    visibility_timeout_seconds: Optional[float] = None,
    force_all: bool = False,
) -> int:
    """Recover jobs orphaned in PROCESSING_KEY after worker crashes past visibility timeout."""
    timeout_s = (
        float(getattr(settings, "WORKER_VISIBILITY_TIMEOUT_SECONDS", 300))
        if visibility_timeout_seconds is None
        else float(visibility_timeout_seconds)
    )
    items = await client.lrange(PROCESSING_KEY, 0, -1)
    if not items:
        return 0
    now = time.time()
    max_attempts = max(1, int(getattr(settings, "WORKER_RETRY_MAX_ATTEMPTS", 3)))
    recovered = 0

    for raw in items:
        claim_ts_raw = await client.hget(PROCESSING_META_KEY, raw)
        claim_ts = float(claim_ts_raw) if claim_ts_raw is not None else 0.0
        if not force_all and claim_ts and (now - claim_ts) < timeout_s:
            continue

        try:
            payload = json.loads(raw)
        except Exception as exc:
            await _send_to_dlq(client, raw, None, f"Invalid JSON in processing queue: {exc}", 1)
            recovered += 1
            continue

        attempt = int(payload.get("_attempt", 0)) + 1
        if attempt >= max_attempts:
            await _send_to_dlq(client, raw, payload, "Worker visibility timeout exceeded max retry attempts", attempt)
            await _mark_run_dead_letter_failed(payload, "Worker visibility timeout exceeded max retry attempts")
        else:
            payload["_attempt"] = attempt
            payload["_recovered_at"] = now
            await client.rpush(QUEUE_KEY, json.dumps(payload))
            await _ack_processing(client, raw)
        recovered += 1

    return recovered


async def handle_claimed_job(client: Any, raw: str) -> str:
    """Process one job currently in PROCESSING_KEY with idempotency, retries, and DLQ handling."""
    await client.hset(PROCESSING_META_KEY, raw, str(time.time()))
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("Job payload must be a JSON object")
    except Exception as exc:
        await _send_to_dlq(client, raw, None, f"Malformed job JSON: {exc}", 1)
        return "dlq"

    job_id = str(payload.get("_job_id") or payload.get("run_id") or uuid.uuid4())
    attempt = int(payload.get("_attempt", 0))
    max_attempts = max(1, int(getattr(settings, "WORKER_RETRY_MAX_ATTEMPTS", 3)))
    base_delay = max(0.0, float(getattr(settings, "WORKER_RETRY_BASE_DELAY_SECONDS", 0.5)))

    try:
        if await _is_job_already_completed(client, payload, job_id):
            logger.info("Skipping already completed job_id=%s", job_id)
            await _ack_processing(client, raw)
            return "duplicate_skipped"

        logger.info("Processing job: %s run_id=%s attempt=%d", payload.get("type"), payload.get("run_id"), attempt)
        await process_job_payload(payload)
        await client.set(f"{COMPLETED_KEY_PREFIX}{job_id}", "1", ex=COMPLETED_TTL_SECONDS)
        await _ack_processing(client, raw)
        return "completed"
    except asyncio.CancelledError:
        logger.warning("Job cancelled mid-flight (job_id=%s); requeuing cleanly", job_id)
        await _requeue_processing(client, raw)
        raise
    except Exception as exc:
        next_attempt = attempt + 1
        logger.exception("Worker failed job_id=%s (attempt %d/%d): %s", job_id, next_attempt, max_attempts, exc)
        if next_attempt < max_attempts:
            delay = base_delay * (2**attempt)
            retry_payload = dict(payload)
            retry_payload["_job_id"] = job_id
            retry_payload["_attempt"] = next_attempt
            retry_payload["_last_error"] = str(exc)[:500]
            await client.zadd(RETRY_ZSET_KEY, {json.dumps(retry_payload): time.time() + delay})
            await _ack_processing(client, raw)
            return "retried"

        await _send_to_dlq(client, raw, payload, str(exc), next_attempt)
        await _mark_run_dead_letter_failed(payload, str(exc))
        return "dlq"


def _create_async_redis_client() -> tuple[aioredis.ConnectionPool, aioredis.Redis]:
    """Create a pooled redis.asyncio client configured for non-blocking worker operations."""
    pool = aioredis.ConnectionPool.from_url(
        settings.REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=5.0,
        socket_timeout=5.0,
        retry_on_timeout=True,
    )
    client = aioredis.Redis(connection_pool=pool)
    return pool, client


async def _close_async_redis(client: Any, pool: Optional[aioredis.ConnectionPool]) -> None:
    if client is not None:
        close_fn = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close_fn is not None:
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res
    if pool is not None:
        disc_res = pool.disconnect()
        if asyncio.iscoroutine(disc_res):
            await disc_res


def _install_signal_handlers(loop: asyncio.AbstractEventLoop, stop_event: asyncio.Event) -> list[tuple[int, Any]]:
    """Register SIGTERM/SIGINT graceful shutdown handlers safely across Linux & Windows."""
    previous: list[tuple[int, Any]] = []

    def _request_stop(*_args):
        stop_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, _request_stop)
            previous.append((sig, "loop"))
        except (NotImplementedError, RuntimeError):
            try:
                old = signal.getsignal(sig)
                signal.signal(sig, _request_stop)
                previous.append((sig, old))
            except (ValueError, OSError, RuntimeError):
                pass
    return previous


def _restore_signal_handlers(loop: asyncio.AbstractEventLoop, handlers: list[tuple[int, Any]]) -> None:
    for sig, prev in handlers:
        try:
            if prev == "loop":
                loop.remove_signal_handler(sig)
            else:
                signal.signal(sig, prev)
        except Exception:
            pass


async def run_worker_loop(
    once: bool = False,
    stop_event: Optional[asyncio.Event] = None,
    max_cycles: Optional[int] = None,
) -> None:
    """Run the async Redis worker loop with BLMOVE claiming, retries, recovery, and graceful shutdown."""
    settings.validate_production_security()
    await create_tables()

    shutdown_event = stop_event or asyncio.Event()
    pool, client = _create_async_redis_client()
    loop = asyncio.get_running_loop()
    installed_signals = _install_signal_handlers(loop, shutdown_event)

    logger.info(
        f"AutoSage ML Worker listening on Redis queue '{QUEUE_KEY}' ({redact_url_credentials(settings.REDIS_URL)})"
    )
    last_sched_tick = 0.0
    in_flight_task: Optional[asyncio.Task] = None
    cycles = 0

    try:
        try:
            await recover_stale_jobs(client)
        except Exception as exc:
            logger.warning("Initial stale job recovery skipped/failed: %s", exc)

        while not shutdown_event.is_set():
            if max_cycles is not None and cycles >= max_cycles:
                break
            cycles += 1

            try:
                await promote_due_retries(client)
                await recover_stale_jobs(client)
                raw = await client.blmove(QUEUE_KEY, PROCESSING_KEY, timeout=2, src="LEFT", dest="RIGHT")
            except (aioredis.RedisError, OSError, ConnectionError) as exc:
                logger.warning("Redis connection error in worker loop: %s", exc)
                if once:
                    break
                await asyncio.sleep(1.0)
                continue

            if raw:
                in_flight_task = asyncio.create_task(handle_claimed_job(client, raw))
                while not in_flight_task.done():
                    if shutdown_event.is_set():
                        grace = max(0.1, float(getattr(settings, "WORKER_SHUTDOWN_GRACE_SECONDS", 30.0)))
                        try:
                            await asyncio.wait_for(asyncio.shield(in_flight_task), timeout=grace)
                        except asyncio.TimeoutError:
                            logger.warning("Graceful shutdown timeout reached; cancelling active job to requeue")
                            in_flight_task.cancel()
                            try:
                                await in_flight_task
                            except asyncio.CancelledError:
                                pass
                        break
                    done, _ = await asyncio.wait({in_flight_task}, timeout=0.25)
                    if done:
                        break
                if in_flight_task.done() and not in_flight_task.cancelled():
                    exc = in_flight_task.exception()
                    if exc is not None:
                        logger.error("Unexpected job wrapper error: %s", exc)
                in_flight_task = None
                if once:
                    break

            now = time.monotonic()
            if settings.ENABLE_SCHEDULER and not shutdown_event.is_set() and (now - last_sched_tick) >= 30.0:
                last_sched_tick = now
                try:
                    await scheduler_service.run_due_jobs_tick()
                except Exception as e:
                    logger.warning(f"Worker scheduler tick warning: {e}")

            if once:
                break
    finally:
        if in_flight_task is not None and not in_flight_task.done():
            in_flight_task.cancel()
            try:
                await in_flight_task
            except asyncio.CancelledError:
                pass
        _restore_signal_handlers(loop, installed_signals)
        await _close_async_redis(client, pool)


if __name__ == "__main__":
    asyncio.run(run_worker_loop(once=os.getenv("WORKER_RUN_ONCE") == "1"))
