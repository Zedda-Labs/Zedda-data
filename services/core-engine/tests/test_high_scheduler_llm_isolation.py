import asyncio
from datetime import timedelta
import json
import pytest
from sqlalchemy import func, select

from config import settings
from helpers import isolated_app_client
from models.orm_models import DriftReport, OrgProviderKey, ScheduledJob, UsageLedger, utc_now
from services import auth_service, scheduler_service


@pytest.fixture()
def isolated_env(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.setattr(settings, "ALLOW_PLATFORM_LLM_KEY_FALLBACK", False)
    with isolated_app_client(monkeypatch, prefix="autosage_auth06_inf03_") as env:
        yield env


def _csv_bytes(rows: int = 35) -> bytes:
    lines = ["age,income,score,churn"]
    for i in range(rows):
        age = 22 + (i % 40)
        income = 32000 + (i * 900) % 60000
        score = round(0.15 + (i % 15) * 0.05, 3)
        churn = "yes" if (age > 40 and score < 0.5) else "no"
        lines.append(f"{age},{income},{score},{churn}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_scheduler_ownership_atomic_tick_recovery_and_quota(isolated_env):
    """AUTH-06 + INFRA-03: Cross-project scheduler rejected, concurrent ticks execute once, expired leases recover, quota enforced."""
    client, _, session_factory, _ = isolated_env

    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "sched-a@org.io", "password": "Password123!", "org_name": "Sched Org A"},
    ).json()
    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "sched-b@org.io", "password": "Password123!", "org_name": "Sched Org B"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    pid_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "Sched Proj A"}).json()["id"]
    pid_b = client.post("/api/v1/projects", headers=hdr_b, json={"name": "Sched Proj B"}).json()["id"]

    ds_a = client.post(
        "/api/v1/datasets/upload",
        headers=hdr_a,
        data={"project_id": pid_a},
        files={"file": ("a.csv", _csv_bytes(), "text/csv")},
    ).json()["id"]
    ds_b = client.post(
        "/api/v1/datasets/upload",
        headers=hdr_b,
        data={"project_id": pid_b},
        files={"file": ("b.csv", _csv_bytes(), "text/csv")},
    ).json()["id"]

    tr_b = client.post(
        f"/api/v1/training/{pid_b}/run?wait=true",
        headers=hdr_b,
        json={
            "dataset_id": ds_b,
            "target_column": "churn",
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    art_b = next(m["id"] for m in tr_b["models"] if m["is_best"])
    dep_b = client.post(f"/api/v1/projects/{pid_b}/deploy", headers=hdr_b, json={"model_artifact_id": art_b}).json()["id"]

    # 1. Org A cannot schedule referencing Org B's deployment_id or dataset_id
    assert client.post(
        f"/api/v1/projects/{pid_a}/schedules",
        headers=hdr_a,
        json={"name": "Cross Deploy", "deployment_id": dep_b, "interval_minutes": 60, "psi_threshold": 0.2},
    ).status_code == 403
    assert client.post(
        f"/api/v1/projects/{pid_a}/schedules",
        headers=hdr_a,
        json={"name": "Cross Dataset", "dataset_id": ds_b, "interval_minutes": 60, "psi_threshold": 0.2},
    ).status_code == 403

    # Create valid deployment + schedule in Org A
    tr_a = client.post(
        f"/api/v1/training/{pid_a}/run?wait=true",
        headers=hdr_a,
        json={
            "dataset_id": ds_a,
            "target_column": "churn",
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    art_a = next(m["id"] for m in tr_a["models"] if m["is_best"])
    dep_a = client.post(f"/api/v1/projects/{pid_a}/deploy", headers=hdr_a, json={"model_artifact_id": art_a}).json()["id"]

    sched = client.post(
        f"/api/v1/projects/{pid_a}/schedules",
        headers=hdr_a,
        json={"name": "OrgA Drift Monitor", "deployment_id": dep_a, "dataset_id": ds_a, "interval_minutes": 60, "psi_threshold": 5.0},
    )
    assert sched.status_code == 201, sched.text
    job_id = sched.json()["id"]

    # 2. Simultaneous ticks against 1 due job: EXACTLY ONE DriftReport must be created
    async def _make_due_and_race():
        async with session_factory() as db:
            job = await db.get(ScheduledJob, job_id)
            job.next_run_at = utc_now() - timedelta(minutes=2)
            await db.commit()

        counts = await asyncio.gather(
            scheduler_service.run_due_jobs_tick(),
            scheduler_service.run_due_jobs_tick(),
        )
        assert sum(counts) == 1
        async with session_factory() as db:
            n_reports = (
                await db.execute(select(func.count(DriftReport.id)).where(DriftReport.deployment_id == dep_a))
            ).scalar()
            assert int(n_reports) == 1

    asyncio.run(_make_due_and_race())

    # 3. Abandoned/expired lease recovery: stale lock from dead worker gets claimed and recovers cleanly
    async def _recover_expired_lease():
        async with session_factory() as db:
            job = await db.get(ScheduledJob, job_id)
            job.locked_by = "crashed-worker-99"
            job.locked_until = utc_now() - timedelta(minutes=1)
            job.next_run_at = utc_now() - timedelta(minutes=1)
            await db.commit()

        executed = await scheduler_service.run_due_jobs_tick()
        assert executed == 1
        async with session_factory() as db:
            job = await db.get(ScheduledJob, job_id)
            assert job.locked_by is None
            assert job.locked_until is None
            n_reports = (
                await db.execute(select(func.count(DriftReport.id)).where(DriftReport.deployment_id == dep_a))
            ).scalar()
            assert int(n_reports) == 2

    asyncio.run(_recover_expired_lease())

    # 4. Auto-retrain enforces training_runs quota (Free tier limit = 10/month)
    async def _exhaust_and_trigger_quota():
        async with session_factory() as db:
            job = await db.get(ScheduledJob, job_id)
            job.psi_threshold = 0.0  # force exceeded -> retrain path
            job.next_run_at = utc_now() - timedelta(minutes=1)
            db.add(
                UsageLedger(
                    org_id=org_a["org_id"],
                    project_id=pid_a,
                    period_ym=utc_now().strftime("%Y-%m"),
                    metric="training_runs",
                    quantity=10.0,
                )
            )
            await db.commit()

        res = await scheduler_service.run_scheduled_job_by_id(job_id)
        assert res["status"] == "quota_exceeded", res

    asyncio.run(_exhaust_and_trigger_quota())


def test_llm_credentials_evals_and_studio_chat_isolation(isolated_env, monkeypatch):
    """AUTH-06: No org_id IS NULL / env credential leakage; evals & studio-chat enforce ownership, budget, and quotas."""
    client, _, session_factory, _ = isolated_env

    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "llma@org.io", "password": "Password123!", "org_name": "LLM Org A"},
    ).json()
    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "llmb@org.io", "password": "Password123!", "org_name": "LLM Org B"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    # Invite a read-only viewer in Org A
    inv_v = client.post("/api/v1/auth/orgs/invite", headers=hdr_a, json={"email": "v@org.io", "role": "viewer"}).json()
    client.post("/api/v1/auth/orgs/invitations/accept", json={"token": inv_v["invite_token"], "password": "Password123!"})
    v_tok = client.post("/api/v1/auth/login", json={"email": "v@org.io", "password": "Password123!"}).json()["access_token"]
    hdr_v = {"Authorization": f"Bearer {v_tok}"}

    pid_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "A LLM"}).json()["id"]

    # Seed an unscoped (`org_id IS NULL`) provider key and global env key
    async def _seed_unscoped():
        async with session_factory() as db:
            db.add(
                OrgProviderKey(
                    org_id=None,
                    provider="openai",
                    encrypted_api_key=auth_service.encrypt_secret("sk-unscoped-secret-must-not-leak"),
                    is_active=True,
                )
            )
            await db.commit()

    asyncio.run(_seed_unscoped())

    # Org B MUST NOT resolve the unscoped DB key or env fallback key
    from routers.llm_ops import _resolve_provider_credentials

    async def _check_creds():
        async with session_factory() as db:
            with monkeypatch.context() as mp:
                mp.setattr(settings, "ENV", "production")
                mp.setattr(settings, "OPENAI_API_KEY", "sk-platform-env-key")
                mp.setattr(settings, "ALLOW_PLATFORM_LLM_KEY_FALLBACK", False)
                key_b, _ = await _resolve_provider_credentials(db, org_b["org_id"], "openai")
                assert key_b == ""

                # Explicit opt-in flag permits platform key fallback when intended
                mp.setattr(settings, "ALLOW_PLATFORM_LLM_KEY_FALLBACK", True)
                key_opt_in, _ = await _resolve_provider_credentials(db, org_b["org_id"], "openai")
                assert key_opt_in == "sk-platform-env-key"

    asyncio.run(_check_creds())

    # /evals/run & /evals/upload enforce project ownership (Org B -> 403) and viewer RBAC (403)
    assert client.post(
        "/api/v1/llm/evals/run",
        headers=hdr_b,
        json={
            "name": "Cross Eval",
            "project_id": pid_a,
            "cases": [{"prompt": "Q", "expected_output": "A", "actual_output": "A"}],
        },
    ).status_code == 403

    assert client.post(
        "/api/v1/llm/evals/run",
        headers=hdr_v,
        json={
            "name": "Viewer Eval",
            "project_id": pid_a,
            "cases": [{"prompt": "Q", "expected_output": "A", "actual_output": "A"}],
        },
    ).status_code == 403

    csv_data = b"prompt,expected_output,actual_output\nWhat is ML?,AI,AI\n"
    assert client.post(
        "/api/v1/llm/evals/upload",
        headers=hdr_b,
        data={"name": "Cross Upload", "project_id": pid_a},
        files={"file": ("e.csv", csv_data, "text/csv")},
    ).status_code == 403

    # /evals/run consumes Org A's budget & records llm_tokens in UsageLedger
    ev_ok = client.post(
        "/api/v1/llm/evals/run",
        headers=hdr_a,
        json={
            "name": "OrgA Metered Eval",
            "project_id": pid_a,
            "cases": [{"prompt": "What drift metric?", "expected_output": "PSI", "actual_output": "PSI"}],
        },
    )
    assert ev_ok.status_code == 200, ev_ok.text
    assert ev_ok.json()["total_tokens"] > 0

    usage_a = client.get("/api/v1/billing/usage", headers=hdr_a).json()
    assert usage_a["usage"]["llm_tokens"] > 0

    # /studio-chat enforces project ownership + budget hard-cap
    assert client.post(
        "/api/v1/llm/studio-chat",
        headers=hdr_b,
        json={"question": "Summarize project", "project_id": pid_a},
    ).status_code == 403

    client.put(
        "/api/v1/llm/budget",
        headers=hdr_a,
        json={"monthly_budget_usd": 0.0000001, "alert_threshold_pct": 50.0, "hard_cap_enabled": True},
    )
    # Seed tiny positive spend first so spend >= cap
    async def _seed_spend():
        from models.orm_models import LLMRequestLog
        async with session_factory() as db:
            db.add(LLMRequestLog(org_id=org_a["org_id"], project_id=pid_a, provider="openai", model="gpt-4o-mini", estimated_cost_usd=0.01, status="success"))
            await db.commit()

    asyncio.run(_seed_spend())
    assert client.post(
        "/api/v1/llm/studio-chat",
        headers=hdr_a,
        json={"question": "Tell me about model metrics", "project_id": pid_a},
    ).status_code == 402
    assert client.post(
        "/api/v1/llm/evals/run",
        headers=hdr_a,
        json={
            "name": "Over Budget Eval",
            "project_id": pid_a,
            "cases": [{"prompt": "Q", "expected_output": "A", "actual_output": "A"}],
        },
    ).status_code == 402

