import asyncio
import json
import sys
import pathlib
import time
import yaml
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from fastapi.testclient import TestClient

from config import settings
import main
import storage as s3
from helpers import isolated_app_client

WORKER_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "ml-worker")
if WORKER_DIR not in sys.path:
    sys.path.insert(0, WORKER_DIR)

import worker as ml_worker


class _DummyBody:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class _MockS3Client:
    def __init__(self, behavior="ok", max_transient_failures=0):
        self.behavior = behavior
        self.max_transient_failures = max_transient_failures
        self.calls = {"put": 0, "get": 0, "head": 0, "del": 0, "head_bucket": 0, "create_bucket": 0}
        self.objects: dict[tuple[str, str], bytes] = {}

    def head_bucket(self, Bucket: str):
        self.calls["head_bucket"] += 1
        if self.behavior == "auth_fail":
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "Forbidden"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "HeadBucket")
        if self.behavior == "down":
            raise EndpointConnectionError(endpoint_url="http://minio:9000")

    def create_bucket(self, Bucket: str):
        self.calls["create_bucket"] += 1

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "application/octet-stream"):
        self.calls["put"] += 1
        if self.behavior == "auth_fail":
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "Access Denied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
        if self.behavior == "down":
            raise EndpointConnectionError(endpoint_url="http://minio:9000")
        if self.behavior == "transient_then_ok" and self.calls["put"] <= self.max_transient_failures:
            raise EndpointConnectionError(endpoint_url="http://minio:9000")
        self.objects[(Bucket, Key)] = Body
        return {"ResponseMetadata": {"HTTPStatusCode": 200}, "ETag": '"etag123"'}

    def get_object(self, Bucket: str, Key: str):
        self.calls["get"] += 1
        if self.behavior == "auth_fail":
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "Access Denied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "GetObject")
        if self.behavior == "down":
            raise EndpointConnectionError(endpoint_url="http://minio:9000")
        if self.behavior == "truncated":
            return {"Body": _DummyBody(b"abc"), "ContentLength": 100}
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "Not found"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, "GetObject")
        data = self.objects[(Bucket, Key)]
        return {"Body": _DummyBody(data), "ContentLength": len(data)}

    def head_object(self, Bucket: str, Key: str):
        self.calls["head"] += 1
        if self.behavior == "auth_fail":
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "Access Denied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "HeadObject")
        if self.behavior == "down":
            raise EndpointConnectionError(endpoint_url="http://minio:9000")
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def delete_object(self, Bucket: str, Key: str):
        self.calls["del"] += 1
        if self.behavior == "down":
            raise EndpointConnectionError(endpoint_url="http://minio:9000")
        self.objects.pop((Bucket, Key), None)


def test_infra04_s3_client_reuse_retries_and_strict_mode(monkeypatch, tmp_path):
    """INFRA-04: Reuse cached boto3 client, reject silent local fallback in strict prod mode, and never retry permanent errors."""
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(tmp_path / "local_store"))
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://minio.internal:9000")
    monkeypatch.setattr(settings, "S3_ACCESS_KEY", "prod_access_key")
    monkeypatch.setattr(settings, "S3_SECRET_KEY", "prod_secret_key_strong_123")
    monkeypatch.setattr(settings, "S3_RETRY_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(settings, "S3_MAX_ATTEMPTS", 3)
    s3.reset_s3_client()

    # 1. Client pooling reuses a single boto3 client instance per config
    created_clients = []
    import boto3
    def _fake_boto_client(service, **kwargs):
        c = _MockS3Client()
        created_clients.append((c, kwargs))
        return c

    monkeypatch.setattr(boto3, "client", _fake_boto_client)
    c1 = s3._get_s3_client()
    c2 = s3._get_s3_client()
    assert c1 is c2
    assert len(created_clients) == 1
    assert created_clients[0][1]["config"].read_timeout >= 30.0

    # Large transfer & S3 success round-trip
    monkeypatch.setattr(settings, "ENV", "production")
    monkeypatch.setattr(settings, "S3_STRICT_MODE", True)
    large_payload = b"M" * (2 * 1024 * 1024)
    key = "projects/p1/models/r1/large.onnx"
    s3.upload_file(large_payload, settings.S3_BUCKET_MODELS, key)
    assert s3.download_file(settings.S3_BUCKET_MODELS, key) == large_payload
    # Strict mode MUST NOT have silently duplicated files to local storage on S3 success
    assert not s3.resolve_safe_local_path(settings.S3_BUCKET_MODELS, key).exists()

    # 2. Transient outage recovers cleanly via retry without failing
    transient_client = _MockS3Client(behavior="transient_then_ok", max_transient_failures=2)
    monkeypatch.setattr(s3, "_get_s3_client", lambda: transient_client)
    s3.upload_file(b"recovered-bytes", settings.S3_BUCKET_MODELS, "projects/p1/models/r1/retry.bin")
    assert transient_client.calls["put"] == 3

    # 3. Permanent S3 auth error MUST NOT retry 3x and MUST fail closed in strict mode (no local write!)
    auth_client = _MockS3Client(behavior="auth_fail")
    monkeypatch.setattr(s3, "_get_s3_client", lambda: auth_client)
    local_target = s3.resolve_safe_local_path(settings.S3_BUCKET_MODELS, "projects/p1/models/r1/auth_fail.bin")
    with pytest.raises(s3.StorageBackendError):
        s3.upload_file(b"secret", settings.S3_BUCKET_MODELS, "projects/p1/models/r1/auth_fail.bin")
    assert auth_client.calls["put"] == 1
    assert not local_target.exists()

    # 4. S3 connection outage in strict mode raises StorageBackendError & does NOT touch local disk
    down_client = _MockS3Client(behavior="down")
    monkeypatch.setattr(s3, "_get_s3_client", lambda: down_client)
    with pytest.raises(s3.StorageBackendError):
        s3.upload_file(b"secret", settings.S3_BUCKET_MODELS, "projects/p1/models/r1/outage.bin")
    with pytest.raises(s3.StorageBackendError):
        s3.download_file(settings.S3_BUCKET_MODELS, "projects/p1/models/r1/outage.bin")
    with pytest.raises(s3.StorageBackendError):
        s3.file_exists(settings.S3_BUCKET_MODELS, "projects/p1/models/r1/outage.bin")
    with pytest.raises(s3.StorageBackendError):
        s3.delete_file(settings.S3_BUCKET_MODELS, "projects/p1/models/r1/outage.bin")
    assert not s3.resolve_safe_local_path(settings.S3_BUCKET_MODELS, "projects/p1/models/r1/outage.bin").exists()

    # 5. Truncated / incomplete S3 download is rejected as StorageBackendError
    trunc_client = _MockS3Client(behavior="truncated")
    monkeypatch.setattr(s3, "_get_s3_client", lambda: trunc_client)
    with pytest.raises(s3.StorageBackendError, match="Incomplete"):
        s3.download_file(settings.S3_BUCKET_MODELS, key)

    # 6. Non-strict dev mode explicitly allows local disk fallback when S3 unreachable
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "S3_STRICT_MODE", False)
    monkeypatch.setattr(s3, "_get_s3_client", lambda: down_client)
    s3.upload_file(b"dev-fallback", settings.S3_BUCKET_MODELS, "projects/p1/models/r1/dev.bin")
    assert s3.download_file(settings.S3_BUCKET_MODELS, "projects/p1/models/r1/dev.bin") == b"dev-fallback"

    # 7. Docker Compose core-engine & ml-worker share consistent storage env & volume config
    compose = yaml.safe_load((pathlib.Path(__file__).resolve().parents[3] / "docker-compose.yml").read_text(encoding="utf-8"))
    ce_env = dict(item.split("=", 1) for item in compose["services"]["core-engine"]["environment"] if "=" in item)
    wk_env = dict(item.split("=", 1) for item in compose["services"]["ml-worker"]["environment"] if "=" in item)
    for k in ("S3_ENDPOINT_URL", "S3_ACCESS_KEY", "S3_SECRET_KEY"):
        assert ce_env[k] == wk_env[k]
    s3.reset_s3_client()


class _InMemoryAsyncRedis:
    """In-memory async Redis double supporting lists, sorted sets, hashes, KV, and BLMOVE."""

    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.kv: dict[str, str] = {}
        self.closed = False

    async def rpush(self, key: str, value: str) -> int:
        lst = self.lists.setdefault(key, [])
        lst.append(value)
        return len(lst)

    async def lpush(self, key: str, value: str) -> int:
        lst = self.lists.setdefault(key, [])
        lst.insert(0, value)
        return len(lst)

    async def blmove(self, first_list: str, second_list: str, timeout: int = 1, src: str = "LEFT", dest: str = "RIGHT"):
        src_lst = self.lists.setdefault(first_list, [])
        if not src_lst:
            await asyncio.sleep(0.01)
            return None
        item = src_lst.pop(0) if src == "LEFT" else src_lst.pop()
        dst_lst = self.lists.setdefault(second_list, [])
        if dest == "RIGHT":
            dst_lst.append(item)
        else:
            dst_lst.insert(0, item)
        return item

    async def lrem(self, key: str, count: int, value: str) -> int:
        lst = self.lists.get(key, [])
        removed = 0
        new_lst = []
        for x in lst:
            if x == value and (count == 0 or removed < count):
                removed += 1
            else:
                new_lst.append(x)
        self.lists[key] = new_lst
        return removed

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        lst = self.lists.get(key, [])
        return lst[:] if end == -1 else lst[start : end + 1]

    async def hset(self, key: str, field: str, value: str) -> int:
        self.hashes.setdefault(key, {})[field] = value
        return 1

    async def hget(self, key: str, field: str):
        return self.hashes.get(key, {}).get(field)

    async def hdel(self, key: str, field: str) -> int:
        h = self.hashes.get(key, {})
        return 1 if h.pop(field, None) is not None else 0

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        z = self.zsets.setdefault(key, {})
        z.update(mapping)
        return len(mapping)

    async def zrangebyscore(self, key: str, _min: str, max_score: float) -> list[str]:
        z = self.zsets.get(key, {})
        return [m for m, s in sorted(z.items(), key=lambda kv: kv[1]) if s <= float(max_score)]

    async def zrem(self, key: str, member: str) -> int:
        z = self.zsets.get(key, {})
        return 1 if z.pop(member, None) is not None else 0

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.kv[key] = value
        return True

    async def aclose(self):
        self.closed = True


class _DummyAsyncPool:
    def __init__(self):
        self.disconnected = False

    async def disconnect(self):
        self.disconnected = True


def test_infra05_worker_blmove_retries_dlq_recovery_idempotency_and_shutdown(monkeypatch, tmp_path):
    """INFRA-05: Reliable BLMOVE processing queue, bounded retry -> DLQ, stale recovery, idempotency & graceful shutdown."""
    from tests.test_security_prod_config import _isolated_sqlite_engine

    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "ENABLE_SCHEDULER", False)
    monkeypatch.setattr(settings, "WORKER_RETRY_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(settings, "WORKER_RETRY_BASE_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(settings, "WORKER_VISIBILITY_TIMEOUT_SECONDS", 5)
    monkeypatch.setattr(settings, "WORKER_SHUTDOWN_GRACE_SECONDS", 0.1)

    with _isolated_sqlite_engine(monkeypatch, tmp_path / "worker_infra05.db"):
        async def _scenario():
            r = _InMemoryAsyncRedis()
            pool = _DummyAsyncPool()
            monkeypatch.setattr(ml_worker, "_create_async_redis_client", lambda: (pool, r))

            # 1. Normal execution via BLMOVE + duplicate idempotency suppression
            exec_log = []

            async def _run_ok(payload: dict):
                exec_log.append(payload.get("run_id"))

            monkeypatch.setattr(ml_worker, "process_job_payload", _run_ok)
            j1 = json.dumps({"type": "tabular_train", "run_id": "run-ok-1", "_job_id": "job-ok-1", "_attempt": 0})
            await r.rpush(ml_worker.QUEUE_KEY, j1)
            await r.rpush(ml_worker.QUEUE_KEY, j1)  # duplicate delivery

            await ml_worker.run_worker_loop(max_cycles=2)
            assert exec_log == ["run-ok-1"]
            assert r.lists.get(ml_worker.PROCESSING_KEY, []) == []
            assert r.lists.get(ml_worker.DLQ_KEY, []) == []
            assert r.closed is True and pool.disconnected is True

            # 2. Retry backoff -> DLQ when max attempts exhausted (no infinite retry loop)
            r2 = _InMemoryAsyncRedis()
            pool2 = _DummyAsyncPool()
            monkeypatch.setattr(ml_worker, "_create_async_redis_client", lambda: (pool2, r2))
            fail_calls = []

            async def _always_fail(payload: dict):
                fail_calls.append(payload.get("_attempt"))
                raise RuntimeError("boom-training")

            monkeypatch.setattr(ml_worker, "process_job_payload", _always_fail)
            await r2.rpush(
                ml_worker.QUEUE_KEY,
                json.dumps({"type": "tabular_train", "run_id": "run-fail-1", "_job_id": "job-fail-1", "_attempt": 0}),
            )
            await ml_worker.run_worker_loop(max_cycles=4)
            assert fail_calls == [0, 1, 2]
            assert r2.lists.get(ml_worker.QUEUE_KEY, []) == []
            assert r2.lists.get(ml_worker.PROCESSING_KEY, []) == []
            assert len(r2.zsets.get(ml_worker.RETRY_ZSET_KEY, {})) == 0
            dlq_items = [json.loads(x) for x in r2.lists.get(ml_worker.DLQ_KEY, [])]
            assert len(dlq_items) == 1
            assert dlq_items[0]["_dead_letter"] is True
            assert dlq_items[0]["_attempts"] == 3

            # 3. Stale job crash recovery from PROCESSING_KEY back to QUEUE_KEY
            r3 = _InMemoryAsyncRedis()
            pool3 = _DummyAsyncPool()
            monkeypatch.setattr(ml_worker, "_create_async_redis_client", lambda: (pool3, r3))
            orphan_raw = json.dumps({"type": "vision_train", "run_id": "run-orphan-1", "_job_id": "job-orphan-1", "_attempt": 0})
            await r3.rpush(ml_worker.PROCESSING_KEY, orphan_raw)
            await r3.hset(ml_worker.PROCESSING_META_KEY, orphan_raw, str(time.time() - 60))

            recovered_calls = []

            async def _run_recovered(payload: dict):
                recovered_calls.append((payload["run_id"], payload["_attempt"]))

            monkeypatch.setattr(ml_worker, "process_job_payload", _run_recovered)
            await ml_worker.run_worker_loop(once=True)
            assert recovered_calls == [("run-orphan-1", 1)]
            assert r3.lists.get(ml_worker.PROCESSING_KEY, []) == []

            # 4. Graceful shutdown cancels stalled job & requeues cleanly back onto QUEUE_KEY
            r4 = _InMemoryAsyncRedis()
            pool4 = _DummyAsyncPool()
            monkeypatch.setattr(ml_worker, "_create_async_redis_client", lambda: (pool4, r4))
            stop_ev = asyncio.Event()
            started = asyncio.Event()

            async def _slow_job(_payload: dict):
                started.set()
                await asyncio.sleep(5.0)

            monkeypatch.setattr(ml_worker, "process_job_payload", _slow_job)
            await r4.rpush(
                ml_worker.QUEUE_KEY,
                json.dumps({"type": "tabular_train", "run_id": "run-sigterm", "_job_id": "job-sigterm", "_attempt": 0}),
            )

            async def _trigger_stop():
                await started.wait()
                stop_ev.set()

            await asyncio.gather(ml_worker.run_worker_loop(stop_event=stop_ev), _trigger_stop())
            assert len(r4.lists.get(ml_worker.QUEUE_KEY, [])) == 1
            assert r4.lists.get(ml_worker.PROCESSING_KEY, []) == []
            assert r4.closed is True and pool4.disconnected is True

            # 5. Pooled enqueue helper reuses connection pool and closes cleanly
            ml_worker.close_sync_redis_pool()
            pushed = []

            class _FakeSyncRedis:
                def __init__(self, connection_pool=None):
                    self.pool = connection_pool

                def rpush(self, key, val):
                    pushed.append((self.pool, key, json.loads(val)))
                    return len(pushed)

            monkeypatch.setattr(ml_worker.redis, "Redis", _FakeSyncRedis)
            assert ml_worker.enqueue_training_job({"type": "tabular_train", "run_id": "pool-1"}) is True
            assert ml_worker.enqueue_training_job({"type": "tabular_train", "run_id": "pool-2"}) is True
            assert pushed[0][0] is pushed[1][0]
            ml_worker.close_sync_redis_pool()

        asyncio.run(_scenario())
