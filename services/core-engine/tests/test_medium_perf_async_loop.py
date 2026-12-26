"""Regression tests for PERF-01: keep async event loop responsive during heavy CPU/IO work."""

from __future__ import annotations

import asyncio
import time
import uuid

import httpx
import numpy as np
import pytest

from helpers import isolated_app_client
from main import app
from models.orm_models import Deployment, ModelArtifact, Organization, OrgMembership, Project, TrainingRun, User, utc_now
from routers import inference as inference_router
from services import auth_service, drift_service, feature_store_service


class _SlowSyncPipeline:
    classes_ = np.array([0, 1])

    def __init__(self, delay_sec: float = 0.25) -> None:
        self.delay_sec = delay_sec

    def predict(self, df):
        time.sleep(self.delay_sec)
        return np.array([1] * len(df))

    def predict_proba(self, df):
        return np.array([[0.2, 0.8]] * len(df))


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_perf01_") as env:
        yield env


def test_perf01_predict_and_drift_do_not_block_event_loop_health(isolated_env, monkeypatch):
    _, _, session_factory, _ = isolated_env
    org = Organization(id=f"org-{uuid.uuid4().hex[:8]}", name="Perf Org", slug=f"perf-{uuid.uuid4().hex[:8]}")
    project = Project(id=f"proj-{uuid.uuid4().hex[:8]}", name="Perf Project", org_id=org.id)
    run = TrainingRun(
        id=f"run-{uuid.uuid4().hex[:8]}",
        project_id=project.id,
        problem_type="classification",
        target_column="y",
        feature_columns=["x1", "x2"],
        status="completed",
        completed_at=utc_now(),
    )
    storage_key = f"projects/{project.id}/models/{run.id}/slow.joblib"
    art = ModelArtifact(
        id=f"art-{uuid.uuid4().hex[:8]}",
        training_run_id=run.id,
        name="SlowTree",
        algorithm="slow_tree",
        problem_type="classification",
        framework="sklearn",
        artifact_format="joblib",
        storage_key=storage_key,
        target_classes_json=["no", "yes"],
        is_best=True,
        status="completed",
    )
    api_key = f"sec_live_{uuid.uuid4().hex}"
    dep = Deployment(
        id=f"dep-{uuid.uuid4().hex[:8]}",
        project_id=project.id,
        model_artifact_id=art.id,
        version="v1",
        stage="production",
        status="active",
        api_key=api_key,
        endpoint_path="/api/v1/predict/test",
        feature_columns=["x1", "x2"],
        target_column="y",
        problem_type="classification",
        baseline_distributions_json={
            "x1": {"type": "numeric", "binEdges": [0.0, 1.0, 2.0], "binProps": [0.5, 0.5]}
        },
    )
    user = User(
        id=f"user-{uuid.uuid4().hex[:8]}",
        email=f"perf-{uuid.uuid4().hex[:6]}@example.com",
        name="Perf Tester",
        hashed_password="x",
        org_id=org.id,
        role="admin",
    )

    from services import artifact_security

    monkeypatch.setattr(artifact_security, "assert_trusted_tabular_artifact", lambda *a, **kw: None)

    async def _run_perf_checks():
        async with session_factory() as db:
            db.add(org)
            await db.flush()
            db.add(project)
            await db.flush()
            db.add(run)
            await db.flush()
            db.add(art)
            await db.flush()
            db.add(dep)
            db.add(user)
            await db.flush()
            db.add(OrgMembership(org_id=org.id, user_id=user.id, role="admin"))
            await db.commit()

        with inference_router._MODEL_CACHE_LOCK:
            inference_router._MODEL_CACHE[storage_key] = _SlowSyncPipeline(delay_sec=0.3)

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # Warm up httpx ASGI transport & SQLAlchemy/quota cache so measurement isolates worker offload
                assert (await client.get("/health")).status_code == 200
                warm_pred = await client.post(
                    f"/api/v1/predict/{dep.id}",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"features": {"x1": 0.5, "x2": 1.2}},
                )
                assert warm_pred.status_code == 200, warm_pred.text

                predict_tasks = [
                    asyncio.create_task(
                        client.post(
                            f"/api/v1/predict/{dep.id}",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={"features": {"x1": 0.5, "x2": 1.2}},
                        )
                    )
                    for _ in range(3)
                ]

                health_latencies_ms: list[float] = []

                async def _poll_health():
                    # Wait briefly until predict tasks enter threadpool offload
                    await asyncio.sleep(0.03)
                    for _ in range(5):
                        t0 = time.perf_counter()
                        res = await client.get("/health")
                        assert res.status_code == 200
                        health_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        await asyncio.sleep(0.03)

                pred_results, _ = await asyncio.gather(
                    asyncio.gather(*predict_tasks),
                    _poll_health(),
                )
                for resp in pred_results:
                    assert resp.status_code == 200, resp.text
                    assert resp.json()["prediction"] == "yes"

                assert max(health_latencies_ms) < 120.0, f"Event loop blocked by predict: {health_latencies_ms}"

                orig_drift = drift_service.compute_full_drift_report

                def _slow_drift(*args, **kwargs):
                    time.sleep(0.22)
                    return orig_drift(*args, **kwargs)

                monkeypatch.setattr(drift_service, "compute_full_drift_report", _slow_drift)
                user_token = auth_service.create_access_token(user.id, user.email, org.id, user.role)

                drift_latencies_ms: list[float] = []

                async def _poll_health_drift():
                    for _ in range(4):
                        t0 = time.perf_counter()
                        res = await client.get("/health")
                        assert res.status_code == 200
                        drift_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        await asyncio.sleep(0.02)

                drift_resp, _ = await asyncio.gather(
                    client.post(
                        f"/api/v1/projects/{project.id}/deployments/{dep.id}/drift",
                        headers={"Authorization": f"Bearer {user_token}"},
                    ),
                    _poll_health_drift(),
                )
                assert drift_resp.status_code == 200, drift_resp.text
                assert max(drift_latencies_ms) < 120.0, f"Event loop blocked by drift: {drift_latencies_ms}"
        finally:
            with inference_router._MODEL_CACHE_LOCK:
                inference_router._MODEL_CACHE.pop(storage_key, None)

    asyncio.run(_run_perf_checks())


@pytest.mark.asyncio
async def test_perf01_async_feature_store_lookup_nonblocking():
    class _SlowFakeRedis:
        def hgetall(self, key):
            time.sleep(0.2)
            return {"f1": "42"}

    feature_store_service.set_redis_client_override(_SlowFakeRedis())
    try:
        ticks: list[float] = []

        async def _heartbeat():
            for _ in range(5):
                t0 = time.perf_counter()
                await asyncio.sleep(0.015)
                ticks.append((time.perf_counter() - t0) * 1000.0)

        lookup_res, _ = await asyncio.gather(
            feature_store_service.aget_entity_features("fv-1", "ent-1"),
            _heartbeat(),
        )
        assert lookup_res["cache_hit"] is True
        assert lookup_res["features"] == {"f1": 42}
        assert max(ticks) < 100.0, f"Feature lookup stalled asyncio loop: {ticks}"
    finally:
        feature_store_service.set_redis_client_override(None)
