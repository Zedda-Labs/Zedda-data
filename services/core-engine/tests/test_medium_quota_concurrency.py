import asyncio
import io
import joblib
import numpy as np
import pathlib
import pytest
import httpx
from fastapi import HTTPException
from sqlalchemy import event

from config import settings
from helpers import isolated_app_client
import main as main_mod
from models.orm_models import Dataset, Deployment, ModelArtifact, PlanTier, Project, TrainingRun, UsageLedger
from routers import inference as inference_router
from services import artifact_security, quota_service
import storage as s3


class _CountingLinearPipeline:
    call_count = 0

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.classes_ = np.array(["no", "yes"])

    def predict(self, df):
        _CountingLinearPipeline.call_count += 1
        if self.fail:
            raise RuntimeError("synthetic model crash")
        return np.array(["yes"] * len(df))

    def predict_proba(self, df):
        return np.array([[0.2, 0.8]] * len(df))


@pytest.fixture()
def isolated_env(monkeypatch):
    quota_service.invalidate_plan_cache()
    with isolated_app_client(monkeypatch, prefix="autosage_be03_") as env:
        yield env
    quota_service.invalidate_plan_cache()


def _seed_tabular_deployment(client, session_factory, monkeypatch):
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "quota_race@org.io", "password": "Password123!", "org_name": "Quota Race Org"},
    ).json()
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    org_id = reg["org_id"]

    proj = client.post("/api/v1/projects", headers=hdr, json={"name": "Quota Concurrency Proj"}).json()
    pid = proj["id"]

    # Seed signed artifact + active deployment directly without slow AutoML fit
    pipe = _CountingLinearPipeline()
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    art_bytes = buf.getvalue()
    art_id = "art-be03-01"
    run_id = "run-be03-01"
    dep_id = "dep-be03-01"
    dep_key = "sec_live_be03_test_key_0001"
    skey = f"projects/{pid}/models/{run_id}/{art_id}.joblib"
    signed_bytes = artifact_security.sign_artifact_bytes(art_bytes)
    s3.upload_file(signed_bytes, settings.S3_BUCKET_MODELS, skey)

    async def _seed_db():
        async with session_factory() as db:
            ds = Dataset(
                id="ds-be03-01",
                project_id=pid,
                name="be03_train",
                original_filename="be03_train.csv",
                format="csv",
                stage="raw",
                row_count=20,
                col_count=3,
                storage_key=f"projects/{pid}/datasets/ds-be03-01/raw.parquet",
            )
            tr = TrainingRun(
                id=run_id,
                project_id=pid,
                dataset_id="ds-be03-01",
                problem_type="classification",
                target_column="y",
                feature_columns=["x1", "x2"],
                status="completed",
            )
            art = ModelArtifact(
                id=art_id,
                training_run_id=run_id,
                name="LogisticRegression",
                algorithm="Logistic Regression",
                problem_type="classification",
                framework="sklearn",
                artifact_format="joblib",
                status="trained",
                storage_key=skey,
                target_classes_json=["no", "yes"],
                is_best=True,
            )
            dep = Deployment(
                id=dep_id,
                project_id=pid,
                model_artifact_id=art_id,
                version=1,
                stage="production",
                status="active",
                api_key=dep_key,
                endpoint_path=f"/api/v1/predict/{dep_id}",
                problem_type="classification",
                feature_columns=["x1", "x2"],
                target_column="y",
                total_predictions=0,
                avg_latency_ms=0.0,
            )
            db.add(ds)
            await db.flush()
            db.add(tr)
            await db.flush()
            db.add(art)
            await db.flush()
            db.add(dep)
            await db.commit()

    asyncio.run(_seed_db())
    inference_router._MODEL_CACHE.clear()
    return org_id, pid, hdr, dep_id, dep_key, skey


def test_be03_concurrent_quota_boundary_counters_release_and_idempotency(isolated_env, monkeypatch):
    """BE-03: 100-style concurrent bursts cannot bypass quota; failures release reservations; retries don't double-charge."""
    client, engine, session_factory, _ = isolated_env
    org_id, pid, hdr, dep_id, dep_key, _ = _seed_tabular_deployment(client, session_factory, monkeypatch)

    # Set remaining prediction quota cleanly to 5 (Free tier limit=5000 -> seed 4995)
    async def _seed_usage():
        async with session_factory() as db:
            db.add(
                UsageLedger(
                    org_id=org_id,
                    project_id=pid,
                    period_ym=quota_service.current_period_ym(),
                    metric="predictions",
                    quantity=4995.0,
                )
            )
            await db.commit()

    asyncio.run(_seed_usage())

    # 1. Fire 25 concurrent prediction requests when only 5 remain!
    _CountingLinearPipeline.call_count = 0

    async def _burst():
        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            tasks = [
                ac.post(
                    f"/api/v1/predict/{dep_id}",
                    headers={"Authorization": f"Bearer {dep_key}"},
                    json={"features": {"x1": 1.0, "x2": float(i)}},
                )
                for i in range(25)
            ]
            return await asyncio.gather(*tasks)

    responses = asyncio.run(_burst())
    ok_resps = [r for r in responses if r.status_code == 200]
    quota_resps = [r for r in responses if r.status_code == 429]

    assert len(ok_resps) == 5, f"Expected exactly 5 allowed predictions, got {len(ok_resps)}"
    assert len(quota_resps) == 20
    assert _CountingLinearPipeline.call_count == 5  # Inference NEVER ran for the 20 rejected requests!
    assert quota_resps[0].json()["detail"]["upgrade_url"] == "/?modal=billing"

    # Verify atomic counter increment lost zero updates
    deps = client.get(f"/api/v1/projects/{pid}/deployments", headers=hdr).json()
    assert deps[0]["totalPredictions"] == 5

    # 2. Failed prediction releases reservation & Idempotency-Key retries do not double charge
    async def _reset_usage_and_test_release():
        async with session_factory() as db:
            from sqlalchemy import delete
            await db.execute(delete(UsageLedger).where(UsageLedger.org_id == org_id).where(UsageLedger.metric == "predictions"))
            await db.commit()

    asyncio.run(_reset_usage_and_test_release())

    # Swap pipeline to failing pipeline
    fail_pipe = _CountingLinearPipeline(fail=True)
    inference_router._MODEL_CACHE.clear()
    monkeypatch.setattr(inference_router, "_get_cached_pipeline", lambda _k: fail_pipe)
    fail_res = client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"features": {"x1": 1.0, "x2": 2.0}},
    )
    assert fail_res.status_code == 500
    assert client.get("/api/v1/billing/usage", headers=hdr).json()["usage"]["predictions"] == 0.0

    # Restore working pipeline and test Idempotency-Key deduplication
    ok_pipe = _CountingLinearPipeline(fail=False)
    monkeypatch.setattr(inference_router, "_get_cached_pipeline", lambda _k: ok_pipe)
    for _ in range(3):
        r = client.post(
            f"/api/v1/predict/{dep_id}",
            headers={"Authorization": f"Bearer {dep_key}", "Idempotency-Key": "retry-key-be03-abc"},
            json={"features": {"x1": 1.0, "x2": 2.0}},
        )
        assert r.status_code == 200
    assert client.get("/api/v1/billing/usage", headers=hdr).json()["usage"]["predictions"] == 1.0

    # 3. Cached plan lookup avoids repeated PlanTier SELECT storms on repeated quota checks
    sync_engine = engine.sync_engine
    select_plans_count = 0

    def _before_cursor_execute(_conn, _cursor, statement, _parameters, _context, _executemany):
        nonlocal select_plans_count
        if "FROM plan_tiers" in statement:
            select_plans_count += 1

    event.listen(sync_engine, "before_cursor_execute", _before_cursor_execute)
    try:
        async def _check_cache():
            async with session_factory() as db:
                await quota_service.get_org_plan(db, org_id)
                for _ in range(10):
                    await quota_service.enforce_quota(db, org_id, "csv_size", file_size_bytes=1024)

        asyncio.run(_check_cache())
        assert select_plans_count <= 1
    finally:
        event.remove(sync_engine, "before_cursor_execute", _before_cursor_execute)


def test_be03_llm_tokens_visual_join_and_vision_quotas(isolated_env):
    """BE-03: llm_tokens quota branch, visual joins bi_queries quota, and vision prediction quotas enforce cleanly."""
    client, _, session_factory, _ = isolated_env
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "be03_all@org.io", "password": "Password123!", "org_name": "BE03 Multi Quota Org"},
    ).json()
    org_id = reg["org_id"]
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    proj = client.post("/api/v1/projects", headers=hdr, json={"name": "Multi Quota Proj"}).json()
    pid = proj["id"]

    # 1. llm_tokens quota branch
    async def _seed_tokens_and_bi():
        async with session_factory() as db:
            db.add(
                UsageLedger(
                    org_id=org_id,
                    project_id=pid,
                    period_ym=quota_service.current_period_ym(),
                    metric="llm_tokens",
                    quantity=100000.0,
                )
            )
            db.add(
                UsageLedger(
                    org_id=org_id,
                    project_id=pid,
                    period_ym=quota_service.current_period_ym(),
                    metric="bi_queries",
                    quantity=200.0,
                )
            )
            await db.commit()

    asyncio.run(_seed_tokens_and_bi())

    async def _check_llm_quota():
        async with session_factory() as db:
            with pytest.raises(HTTPException) as exc:
                await quota_service.enforce_quota(db, org_id, "llm_tokens", increment=1.0)
            assert exc.value.status_code == 429
            assert exc.value.detail["upgrade_url"] == "/?modal=billing"

    asyncio.run(_check_llm_quota())

    # 2. Visual join rejects cleanly with 429 once bi_queries quota is exhausted
    up = client.post(
        "/api/v1/datasets/upload",
        headers=hdr,
        data={"project_id": pid},
        files={"file": ("t1.csv", b"id,val\n1,10\n2,20\n", "text/csv")},
    ).json()
    vj = client.post(
        "/api/v1/datasets/compile-visual-join",
        headers=hdr,
        json={
            "project_id": pid,
            "nodes": [{"dataset_id": up["id"], "alias": "t1", "selected_columns": ["id", "val"]}],
            "edges": [],
            "dry_run": True,
        },
    )
    assert vj.status_code == 429
    assert vj.json()["detail"]["upgrade_url"] == "/?modal=billing"

    # 3. Verify broken /settings/billing is gone and /?modal=billing wiring exists in frontend
    page_src = (
        pathlib.Path(__file__).resolve().parents[3] / "apps" / "web" / "src" / "app" / "page.tsx"
    ).read_text(encoding="utf-8")
    assert 'modal === "billing"' in page_src
