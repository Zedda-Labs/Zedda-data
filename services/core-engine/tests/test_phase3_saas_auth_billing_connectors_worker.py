import asyncio
import pathlib
import sqlite3
import subprocess
import sys
import tempfile

import pytest

from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p3_") as env:
        yield env


def _csv_bytes(rows: int = 40) -> bytes:
    lines = ["age,income,score,churn"]
    for i in range(rows):
        age = 22 + (i % 40)
        income = 32000 + (i * 900) % 60000
        score = round(0.15 + (i % 15) * 0.05, 3)
        churn = "yes" if (age > 40 and score < 0.5) else "no"
        lines.append(f"{age},{income},{score},{churn}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_alembic_initial_migration_runs_cleanly(tmp_path):
    """Task 3.0: Verify Alembic initial migration creates all Milestone 1-4 tables on a fresh DB."""
    db_file = tmp_path / "alembic_test.db"
    core_dir = pathlib.Path(__file__).resolve().parents[1]
    env = {"DATABASE_URL": f"sqlite+aiosqlite:///{db_file}", "PATH": ""}
    import os
    run_env = os.environ.copy()
    run_env["DATABASE_URL"] = env["DATABASE_URL"]

    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(core_dir),
        env=run_env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Alembic failed:\n{proc.stdout}\n{proc.stderr}"

    conn = sqlite3.connect(str(db_file))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()
    for expected in (
        "users", "organizations", "org_memberships", "plan_tiers", "org_subscriptions",
        "usage_ledgers", "projects", "datasets", "data_connections", "training_runs",
        "model_artifacts", "deployments", "scheduled_jobs", "registered_models",
        "model_versions", "governance_audit_logs", "org_provider_keys", "org_llm_budgets",
        "llm_request_logs", "llm_eval_runs",
    ):
        assert expected in tables, f"Alembic migration missing table: {expected}"


def test_auth_rbac_tenant_isolation_and_api_key_rotation(isolated_env):
    """Task 3.1: JWT register/login, personal API key rotation, org isolation, invite/switch, and RBAC."""
    client, _, _, _ = isolated_env

    # 1. Register Org A Admin & Org B Admin
    reg_a = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@orga.io", "password": "Password123!", "name": "Alice", "org_name": "Org Alpha"},
    )
    assert reg_a.status_code == 201, reg_a.text
    a_body = reg_a.json()
    a_token = a_body["access_token"]
    a_api_key = a_body["api_key"]
    assert a_api_key.startswith("asg_")
    assert a_body["role"] == "admin"

    reg_b = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@orgb.io", "password": "Password123!", "name": "Bob", "org_name": "Org Beta"},
    )
    assert reg_b.status_code == 201, reg_b.text
    b_token = reg_b.json()["access_token"]
    b_org_id = reg_b.json()["org_id"]

    # 2. Login + /me + Personal API key rotation
    login_a = client.post("/api/v1/auth/login", json={"email": "alice@orga.io", "password": "Password123!"})
    assert login_a.status_code == 200
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": a_api_key}).status_code == 200

    rot = client.post("/api/v1/auth/api-key/rotate", headers={"Authorization": f"Bearer {a_token}"})
    assert rot.status_code == 200
    new_api_key = rot.json()["api_key"]
    assert new_api_key != a_api_key
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": a_api_key}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": new_api_key}).status_code == 200

    # 3. Tenant isolation: Org A creates project + dataset; Org B & unauthenticated cannot access
    proj = client.post(
        "/api/v1/projects",
        headers={"Authorization": f"Bearer {a_token}"},
        json={"name": "Alpha Confidential"},
    )
    assert proj.status_code == 201, proj.text
    proj_id = proj.json()["id"]

    assert client.get(f"/api/v1/projects/{proj_id}").status_code == 401
    assert client.get(f"/api/v1/projects/{proj_id}", headers={"Authorization": f"Bearer {b_token}"}).status_code == 403
    b_list = client.get("/api/v1/projects", headers={"Authorization": f"Bearer {b_token}"}).json()
    assert all(p["id"] != proj_id for p in b_list)

    up = client.post(
        "/api/v1/datasets/upload",
        headers={"Authorization": f"Bearer {a_token}"},
        data={"project_id": proj_id},
        files={"file": ("churn.csv", _csv_bytes(), "text/csv")},
    )
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    # 4. Invite viewer, analyst, and data_scientist into Org A via explicit token acceptance
    for email, role in [("viewer@orga.io", "viewer"), ("analyst@orga.io", "analyst"), ("ds@orga.io", "data_scientist")]:
        inv = client.post(
            "/api/v1/auth/orgs/invite",
            headers={"Authorization": f"Bearer {a_token}"},
            json={"email": email, "role": role},
        )
        assert inv.status_code == 200, inv.text
        acc = client.post(
            "/api/v1/auth/orgs/invitations/accept",
            json={"token": inv.json()["invite_token"], "password": "Password123!"},
        )
        assert acc.status_code == 200, acc.text

    viewer_tok = client.post("/api/v1/auth/login", json={"email": "viewer@orga.io", "password": "Password123!"}).json()["access_token"]
    analyst_tok = client.post("/api/v1/auth/login", json={"email": "analyst@orga.io", "password": "Password123!"}).json()["access_token"]
    ds_tok = client.post("/api/v1/auth/login", json={"email": "ds@orga.io", "password": "Password123!"}).json()["access_token"]

    # Viewer cannot create project
    assert client.post("/api/v1/projects", headers={"Authorization": f"Bearer {viewer_tok}"}, json={"name": "No"}).status_code == 403

    # Train & register model as Data Scientist
    tr = client.post(
        f"/api/v1/training/{proj_id}/run?wait=true",
        headers={"Authorization": f"Bearer {ds_tok}"},
        json={
            "dataset_id": ds_id,
            "target_column": "churn",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        },
    )
    assert tr.status_code == 202, tr.text
    poll = tr.json()
    assert poll["status"] == "completed", poll
    best_id = next(m["id"] for m in poll["models"] if m["is_best"])

    reg = client.post(
        f"/api/v1/projects/{proj_id}/registry/register",
        headers={"Authorization": f"Bearer {ds_tok}"},
        json={"model_artifact_id": best_id, "registered_model_name": "AlphaChurn", "initial_stage": "staging"},
    )
    assert reg.status_code == 200, reg.text
    mv_id = reg.json()["version"]["id"]

    # Viewer & Analyst MUST be blocked (403) from approving or promoting to Production
    assert client.post(
        f"/api/v1/registry/versions/{mv_id}/approve",
        headers={"Authorization": f"Bearer {viewer_tok}"},
        json={"approved": True},
    ).status_code == 403
    assert client.post(
        f"/api/v1/registry/versions/{mv_id}/approve",
        headers={"Authorization": f"Bearer {analyst_tok}"},
        json={"approved": True},
    ).status_code == 403
    assert client.post(
        f"/api/v1/registry/versions/{mv_id}/promote",
        headers={"Authorization": f"Bearer {analyst_tok}"},
        json={"target_stage": "production", "force": True, "reason": "Unauthorized attempt"},
    ).status_code == 403

    # Data Scientist CAN approve and promote to Production
    assert client.post(
        f"/api/v1/registry/versions/{mv_id}/approve",
        headers={"Authorization": f"Bearer {ds_tok}"},
        json={"approved": True, "actor": "ds@orga.io"},
    ).status_code == 200
    prom = client.post(
        f"/api/v1/registry/versions/{mv_id}/promote",
        headers={"Authorization": f"Bearer {ds_tok}"},
        json={"target_stage": "production", "force": True, "reason": "DS verified"},
    )
    assert prom.status_code == 200, prom.text

    # 5. Multi-org invite & explicit consent acceptance -> switch: Org B invites Alice as analyst, Alice accepts, switches to Org B
    inv_ab = client.post(
        "/api/v1/auth/orgs/invite",
        headers={"Authorization": f"Bearer {b_token}"},
        json={"email": "alice@orga.io", "role": "analyst"},
    )
    assert inv_ab.status_code == 200, inv_ab.text
    # Before explicit acceptance, Alice cannot switch into Org B
    assert client.post(
        "/api/v1/auth/orgs/switch",
        headers={"Authorization": f"Bearer {a_token}"},
        json={"org_id": b_org_id},
    ).status_code == 403
    acc_ab = client.post(
        "/api/v1/auth/orgs/invitations/accept",
        headers={"Authorization": f"Bearer {a_token}"},
        json={"token": inv_ab.json()["invite_token"]},
    )
    assert acc_ab.status_code == 200, acc_ab.text
    sw = client.post(
        "/api/v1/auth/orgs/switch",
        headers={"Authorization": f"Bearer {a_token}"},
        json={"org_id": b_org_id},
    )
    assert sw.status_code == 200
    assert sw.json()["org_id"] == b_org_id
    assert sw.json()["role"] == "analyst"
    assert sw.json()["api_key"] is None


def test_saas_plans_quotas_and_billing_webhook(isolated_env, monkeypatch):
    """Task 3.2: Free tier quota enforcement (HTTP 402) and Stripe/LemonSqueezy webhook upgrade."""
    client, _, _, _ = isolated_env

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "quota@org.io", "password": "Password123!", "org_name": "Quota Org"},
    )
    tok = reg.json()["access_token"]
    org_id = reg.json()["org_id"]
    hdr = {"Authorization": f"Bearer {tok}"}

    plans = client.get("/api/v1/billing/plans").json()
    assert {p["id"] for p in plans} == {"free", "pro", "enterprise"}

    # Create 3 separate projects so each can hold an active deployment (Free tier max_concurrent_deployments = 2)
    pids = []
    art_ids = []
    for i in range(3):
        p = client.post("/api/v1/projects", headers=hdr, json={"name": f"QProj {i}"}).json()
        pids.append(p["id"])
        up = client.post(
            "/api/v1/datasets/upload",
            headers=hdr,
            data={"project_id": p["id"]},
            files={"file": (f"d{i}.csv", _csv_bytes(30), "text/csv")},
        ).json()
        tr = client.post(
            f"/api/v1/training/{p['id']}/run?wait=true",
            headers=hdr,
            json={
                "dataset_id": up["id"],
                "target_column": "churn",
                "problem_type": "classification",
                "cv_folds": 2,
                "include_neural_network": False,
            },
        )
        assert tr.status_code == 202, tr.text
        art_ids.append(next(m["id"] for m in tr.json()["models"] if m["is_best"]))

    # First 2 deployments succeed on Free tier
    assert client.post(f"/api/v1/projects/{pids[0]}/deploy", headers=hdr, json={"model_artifact_id": art_ids[0]}).status_code == 200
    assert client.post(f"/api/v1/projects/{pids[1]}/deploy", headers=hdr, json={"model_artifact_id": art_ids[1]}).status_code == 200

    # 3rd concurrent deployment MUST fail with 402 quota_exceeded
    blocked = client.post(f"/api/v1/projects/{pids[2]}/deploy", headers=hdr, json={"model_artifact_id": art_ids[2]})
    assert blocked.status_code == 402, blocked.text
    assert blocked.json()["detail"]["error"] == "quota_exceeded"

    # Unsigned / forged Stripe webhook MUST be rejected with 401
    from config import settings
    import hmac, hashlib, json, time
    monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", "whsec_audit_stripe_secret")
    wh_payload = json.dumps({
        "provider": "stripe",
        "event_id": "evt_p3_upgrade_1",
        "event_type": "checkout.session.completed",
        "payment_status": "paid",
        "org_id": org_id,
        "plan_id": "pro",
        "external_customer_id": "cus_123",
    }).encode("utf-8")
    # Legacy X-Webhook-Signature / malformed sig MUST NOT satisfy Stripe verification
    assert client.post("/api/v1/billing/webhook", content=wh_payload, headers={"Content-Type": "application/json", "X-Webhook-Signature": "bad_sig"}).status_code == 401
    assert client.post("/api/v1/billing/webhook", content=wh_payload, headers={"Content-Type": "application/json", "Stripe-Signature": "bad_sig"}).status_code == 401

    # Properly timestamped + HMAC-signed Stripe-Signature succeeds and upgrades org to Pro
    ts = str(int(time.time()))
    good_sig = hmac.new(b"whsec_audit_stripe_secret", f"{ts}.".encode("utf-8") + wh_payload, hashlib.sha256).hexdigest()
    wh = client.post(
        "/api/v1/billing/webhook",
        content=wh_payload,
        headers={"Content-Type": "application/json", "Stripe-Signature": f"t={ts},v1={good_sig}"},
    )
    assert wh.status_code == 200, wh.text
    assert wh.json()["plan_tier"] == "pro"

    # Now 3rd deployment succeeds!
    assert client.post(f"/api/v1/projects/{pids[2]}/deploy", headers=hdr, json={"model_artifact_id": art_ids[2]}).status_code == 200

    usage = client.get("/api/v1/billing/usage", headers=hdr).json()
    assert usage["plan"]["id"] == "pro"
    assert usage["usage"]["active_deployments"] == 3
    assert usage["usage"]["training_runs"] == 3


def test_external_db_connector_encrypted_preview_and_import(isolated_env, tmp_path):
    """Task 3.3: Encrypted external DB connector, table listing, read-only SQL preview, and snapshot import."""
    client, _, _, _ = isolated_env

    ext_db = tmp_path / "external_warehouse.db"
    conn = sqlite3.connect(str(ext_db))
    conn.execute("CREATE TABLE orders (order_id INTEGER, amount REAL, region TEXT, churned TEXT)")
    for i in range(25):
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?)",
            (i + 1, 100.0 + i * 15, "US" if i % 2 == 0 else "EU", "yes" if i % 3 == 0 else "no"),
        )
    conn.commit()
    conn.close()

    proj = client.post("/api/v1/projects", json={"name": "Connector Warehouse"}).json()
    pid = proj["id"]

    created = client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={
            "name": "Analytics SQLite",
            "connector_type": "sqlite",
            "config": {"path": str(ext_db)},
            "test_before_save": True,
        },
    )
    assert created.status_code == 200, created.text
    conn_id = created.json()["connection"]["id"]
    assert created.json()["test"]["ok"] is True

    tbls = client.get(f"/api/v1/connectors/{conn_id}/tables")
    assert tbls.status_code == 200
    assert "orders" in tbls.json()["tables"]

    # Destructive SQL must be rejected
    bad_sql = client.post(f"/api/v1/connectors/{conn_id}/preview", json={"sql_or_table": "DROP TABLE orders", "limit": 10})
    assert bad_sql.status_code == 400

    prev = client.post(f"/api/v1/connectors/{conn_id}/preview", json={"sql_or_table": "SELECT * FROM orders", "limit": 10})
    assert prev.status_code == 200
    assert prev.json()["total_rows"] == 10
    assert set(prev.json()["columns"]) == {"order_id", "amount", "region", "churned"}

    imp = client.post(
        f"/api/v1/connectors/{conn_id}/import",
        json={"sql_or_table": "orders", "dataset_name": "Orders Snapshot"},
    )
    assert imp.status_code == 200, imp.text
    ds_id = imp.json()["dataset"]["id"]
    assert imp.json()["dataset"]["row_count"] == 25

    # Verify imported snapshot works directly in BI Studio DuckDB query!
    bi = client.post(
        f"/api/v1/datasets/{ds_id}/bi-query",
        json={"group_by": ["region"], "aggregations": [{"column": "amount", "func": "sum", "alias": "rev"}], "filters": []},
    )
    assert bi.status_code == 200, bi.text
    assert len(bi.json()["rows"]) == 2


def test_ml_worker_job_execution_and_drift_retrain_scheduler(isolated_env):
    """Task 3.4: Out-of-process worker job handler + recurring drift-triggered auto-retrain to Staging."""
    client, _, test_session_factory, _ = isolated_env

    proj = client.post("/api/v1/projects", json={"name": "Scheduler AutoRetrain"}).json()
    pid = proj["id"]
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("train.csv", _csv_bytes(50), "text/csv")},
    ).json()
    ds_id = up["id"]

    # Verify ml-worker process_job_payload executes a queued TrainingRun cleanly
    import pathlib
    worker_dir = pathlib.Path(__file__).resolve().parents[2] / "ml-worker"
    if str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))
    import worker as ml_worker

    async def _seed_queued_run():
        from models.orm_models import TrainingRun
        async with test_session_factory() as s:
            r = TrainingRun(
                id="worker-run-01",
                project_id=pid,
                dataset_id=ds_id,
                problem_type="classification",
                target_column="churn",
                test_size=0.2,
                cv_folds=2,
                status="queued",
            )
            s.add(r)
            await s.commit()

    asyncio.run(_seed_queued_run())
    asyncio.run(
        ml_worker.process_job_payload({
            "type": "tabular_train",
            "run_id": "worker-run-01",
            "dataset_id": ds_id,
            "project_id": pid,
            "target_column": "churn",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        })
    )
    run_res = client.get("/api/v1/training/runs/worker-run-01").json()
    assert run_res["status"] == "completed", run_res
    best_art_id = next(m["id"] for m in run_res["models"] if m["is_best"])

    dep = client.post(f"/api/v1/projects/{pid}/deploy", json={"model_artifact_id": best_art_id, "stage": "production"}).json()
    dep_id = dep["id"]
    api_key = dep["api_key"]

    # Send heavily shifted predictions to trigger PSI drift > 0.05
    for _ in range(15):
        client.post(
            f"/api/v1/predict/{dep_id}",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"features": {"age": 95, "income": 250000, "score": 0.99}},
        )

    sched = client.post(
        f"/api/v1/projects/{pid}/schedules",
        json={
            "name": "Hourly Drift Watch",
            "deployment_id": dep_id,
            "dataset_id": ds_id,
            "interval_minutes": 60,
            "psi_threshold": 0.05,
            "auto_register_staging": True,
        },
    )
    assert sched.status_code == 201, sched.text
    job_id = sched.json()["id"]

    exec_res = client.post(f"/api/v1/schedules/{job_id}/run-now")
    assert exec_res.status_code == 200, exec_res.text
    body = exec_res.json()
    assert body["retrainTriggered"] is True
    assert body["trainingStatus"] == "completed"
    assert body["registeredStaging"]["stage"] == "staging"
