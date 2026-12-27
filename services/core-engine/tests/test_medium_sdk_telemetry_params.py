"""Regression tests for SDK-01: SDK run parameter persistence, reliable telemetry retry/bounds, and atomic ONNX caching."""

from __future__ import annotations

import concurrent.futures
import httpx
import pytest

from autosage import AutoSageClient
from autosage.client import _TelemetryBatcher
from helpers import isolated_app_client


def test_sdk01_run_log_params_persisted_on_run_artifact_and_registry(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sdk01_") as (http_client, _, _, _):
        reg = http_client.post(
            "/api/v1/auth/register",
            json={"email": "sdk01@example.com", "password": "StrongPassword123!", "name": "SDK01", "org_name": "SDK01 Org"},
        )
        assert reg.status_code in (200, 201), reg.text
        jwt = reg.json()["access_token"]
        http_client.headers["Authorization"] = f"Bearer {jwt}"
        proj = http_client.post("/api/v1/projects", json={"name": "SDK01 Authed"}).json()
        pid = proj["id"]

        sdk = AutoSageClient(base_url="http://testserver", api_key=jwt, project_id=pid, http_client=http_client)
        try:
            with sdk.start_run("custom-net", params={"epochs": 10, "optimizer": "adam"}) as run:
                run.log_params({"lr": 0.001, "batch_size": 32})
                run.log_metrics({"accuracy": 0.91})
                finish_res = run.finish(status="completed", register_as="CustomNet", stage="staging")

            assert finish_res["params"]["epochs"] == 10
            assert finish_res["params"]["lr"] == 0.001
            assert finish_res["params"]["batch_size"] == 32

            detail = http_client.get(f"/api/v1/projects/{pid}", headers={"Authorization": f"Bearer {jwt}"}).json()
            tr = next(r for r in detail["training_runs"] if r["id"] == run.run_id)
            assert tr["params"]["lr"] == 0.001
            assert tr["models"][0]["params"]["lr"] == 0.001

            registry = http_client.get(f"/api/v1/projects/{pid}/registry", headers={"Authorization": f"Bearer {jwt}"}).json()
            mv = registry["registeredModels"][0]["versions"][0]
            assert mv["params"]["lr"] == 0.001
        finally:
            sdk.close()


def test_sdk01_telemetry_batcher_retry_requeue_and_overflow_bounds():
    calls = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        # Fail first 3 attempts (covering retry attempts within first flush) then succeed on next flush!
        if calls["count"] <= 3:
            return httpx.Response(503, json={"detail": "transient outage"})
        return httpx.Response(200, json={"ingested": 2})

    http = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://testserver")
    client = AutoSageClient(base_url="http://testserver", http_client=http, telemetry_flush_interval=60.0)
    batcher = _TelemetryBatcher(client, flush_interval=60.0, max_queue_size=3, max_retries=1)
    client._telemetry = batcher

    try:
        assert batcher.enqueue("dep-1", {"prediction": 1}) is True
        assert batcher.enqueue("dep-1", {"prediction": 0}) is True
        assert batcher.enqueue("dep-1", {"prediction": 1}) is True
        with pytest.warns(RuntimeWarning, match="telemetry queue full"):
            assert batcher.enqueue("dep-1", {"prediction": 1}) is False
        assert batcher.dropped_count == 1

        # First flush encounters transient 503s -> fails cleanly and re-queues rather than dropping
        sent_first = batcher.flush()
        assert sent_first == 0
        assert batcher.failed_flushes >= 1
        assert batcher._queue.qsize() == 3

        # Next flush succeeds cleanly without losing the 3 queued items
        sent_second = batcher.flush()
        assert sent_second == 3
        assert batcher._queue.qsize() == 0
    finally:
        client.close()


def test_sdk01_atomic_onnx_cache_leaves_no_partial_file(tmp_path):
    def _failing_handler(request: httpx.Request) -> httpx.Response:
        if "/registry/resolve" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "registered_model_name": "EdgeM",
                    "version": 1,
                    "stage": "production",
                    "artifact_id": "art-broken",
                    "deployment_id": "dep-1",
                    "onnx_download_url": "/api/v1/export/models/art-broken/onnx",
                },
            )
        return httpx.Response(200, content=b"")  # empty corrupted body

    http = httpx.Client(transport=httpx.MockTransport(_failing_handler), base_url="http://testserver")
    sdk = AutoSageClient(base_url="http://testserver", http_client=http)
    try:
        loaded = sdk.load_model("EdgeM", cache_local=True, cache_dir=tmp_path)
        assert loaded.is_local_onnx is False
        assert not (tmp_path / "art-broken.onnx").exists()
        assert list(tmp_path.glob("*.tmp")) == []
    finally:
        sdk.close()
