import gzip
import hashlib
import hmac
import json
import types

import pytest

from autosage import UnifiedClient
from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    with isolated_app_client(monkeypatch, prefix="autosage_p5a_") as env:
        yield env


def test_unified_sdk_load_model_local_onnx_and_gzip_telemetry_flush(isolated_env, tmp_path):
    """Phase A: UnifiedClient.load_model() caches ONNX locally and ships gzipped telemetry batches."""
    http_client, _, _, _ = isolated_env

    proj = http_client.post("/api/v1/projects", json={"name": "Edge ONNX Telemetry"}).json()
    pid = proj["id"]

    csv_lines = ["x1,x2,label"]
    for i in range(44):
        x1 = float(i % 10)
        x2 = float((i * 3) % 7)
        label = "high" if (x1 + x2) > 7.5 else "low"
        csv_lines.append(f"{x1},{x2},{label}")
    up = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("edge.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
    )
    assert up.status_code in (200, 201), up.text
    did = approve_suggested_types(http_client, up.json()["id"])

    tr = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "label",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 3,
            "include_neural_network": False,
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(http_client, tr.json().get("id") or tr.json().get("training_run_id"))
    assert run_data["status"] == "completed", run_data

    # Pick Logistic Regression (guaranteed skl2onnx export support)
    logreg = next(m for m in run_data["models"] if "Logistic" in m["name"] and m["status"] == "trained")
    reg = http_client.post(
        f"/api/v1/projects/{pid}/registry/register",
        json={
            "model_artifact_id": logreg["id"],
            "registered_model_name": "churn-edge",
            "initial_stage": "staging",
        },
    )
    assert reg.status_code == 200, reg.text
    vid = reg.json()["version"]["id"]
    assert http_client.post(f"/api/v1/registry/versions/{vid}/approve", json={"approved": True, "actor": "qa"}).status_code == 200
    prom = http_client.post(f"/api/v1/registry/versions/{vid}/promote", json={"target_stage": "production", "actor": "qa"})
    assert prom.status_code == 200, prom.text
    dep_key = prom.json()["deployment"]["api_key"]
    dep_id = prom.json()["deployment"]["id"]

    # Connect via deployment sec_live_ key -> resolve + cache ONNX + local edge predict + flush gzip telemetry
    with UnifiedClient(
        base_url="http://testserver",
        api_key=dep_key,
        project_id=pid,
        http_client=http_client,
        telemetry_flush_interval=60.0,
    ) as ai:
        model = ai.load_model("churn-edge", stage="production", cache_local=True, cache_dir=tmp_path)
        assert model.deployment_id == dep_id
        assert model.is_local_onnx is True
        assert model.onnx_path is not None and model.onnx_path.exists()

        res1 = model.predict({"x1": 9.0, "x2": 5.0}, auto_monitor=True)
        res2 = model.predict({"x1": 1.0, "x2": 1.0}, auto_monitor=True)
        assert res1.source == "edge_onnx"
        assert res1.prediction in ("high", "low")
        assert res1.telemetry_queued is True
        assert res2.telemetry_queued is True

        flushed = ai.flush_telemetry()
        assert flushed == 2

    # Check server persisted PredictionLog & deployment counters
    detail = http_client.get(f"/api/v1/projects/{pid}").json()
    dep_record = next(d for d in detail["deployments"] if d["id"] == dep_id)
    assert dep_record["total_predictions"] == 2
    edge_logs = [pl for pl in detail["prediction_logs"] if pl["deploymentId"] == dep_id]
    assert len(edge_logs) == 2
    assert edge_logs[0]["output"].get("source") == "edge_onnx"

    # Security checks on /ingest/telemetry-batch: bad gzip & mismatched sec_live_ key
    bad_gz = http_client.post(
        "/api/v1/ingest/telemetry-batch",
        headers={"Authorization": f"Bearer {dep_key}", "Content-Encoding": "gzip", "Content-Type": "application/json"},
        content=b"not-valid-gzip",
    )
    assert bad_gz.status_code == 400

    wrong_key = http_client.post(
        "/api/v1/ingest/telemetry-batch",
        headers={"Authorization": "Bearer sec_live_invalid_key", "Content-Type": "application/json"},
        json={"deployment_id": dep_id, "records": [{"input": {"x1": 1}, "prediction": "low", "latency_ms": 0.4}]},
    )
    assert wrong_key.status_code == 403

    # Direct valid gzip call also works cleanly
    raw_gz = gzip.compress(json.dumps({"records": [{"input": {"x1": 2}, "prediction": "low", "latency_ms": 0.5}]}).encode())
    ok_gz = http_client.post(
        "/api/v1/ingest/telemetry-batch",
        headers={"Authorization": f"Bearer {dep_key}", "Content-Encoding": "gzip", "Content-Type": "application/json"},
        content=raw_gz,
    )
    assert ok_gz.status_code == 200 and ok_gz.json()["ingested"] == 1


def test_llm_tags_alerts_and_nested_stripe_webhook(isolated_env, monkeypatch):
    """Phase A: LLM project_tag FinOps attribution, Slack/Discord webhook dispatch, and nested Stripe webhook."""
    http_client, _, _, _ = isolated_env

    reg = http_client.post(
        "/api/v1/auth/register",
        json={"email": "finops@zedda.dev", "password": "Password123!", "org_name": "Zedda FinOps Org"},
    )
    assert reg.status_code in (200, 201), reg.text
    tok = reg.json()["access_token"]
    org_id = reg.json()["org_id"]
    hdr = {"Authorization": f"Bearer {tok}"}

    proj = http_client.post("/api/v1/projects", headers=hdr, json={"name": "Tagged LLM Project"}).json()
    pid = proj["id"]

    # Capture outbound webhook deliveries cleanly
    dispatched = []

    class _FakeResp:
        status_code = 200
        text = "ok"

    async def _fake_post(self, url, json=None, **kwargs):
        dispatched.append({"url": url, "json": json})
        return _FakeResp()

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    # Create Slack AlertChannel & test delivery
    ch_res = http_client.post(
        "/api/v1/alerts/channels",
        headers=hdr,
        json={
            "name": "MLOps Slack",
            "channel_type": "slack",
            "webhook_url": "https://hooks.slack.com/services/T00/B00/SECRET1234",
            "project_id": pid,
            "events": ["drift", "budget_cap"],
        },
    )
    assert ch_res.status_code == 200, ch_res.text
    ch_id = ch_res.json()["id"]
    assert "SECRET" not in ch_res.json()["webhookPreview"]

    test_res = http_client.post(f"/api/v1/alerts/channels/{ch_id}/test", headers=hdr)
    assert test_res.status_code == 200 and test_res.json()["sent"] is True
    assert len(dispatched) == 1 and "blocks" in dispatched[0]["json"]

    # Configure budget with tight cap ($0.0004) so 2 calls succeed + trigger >=50% alert, and 3rd hits hard cap 402
    http_client.put(
        "/api/v1/llm/budget",
        headers=hdr,
        json={"monthly_budget_usd": 0.0004, "alert_threshold_pct": 50.0, "hard_cap_enabled": True},
    )

    with UnifiedClient(base_url="http://testserver", api_key=tok, project_id=pid, http_client=http_client) as ai:
        r1 = ai.llm.generate(
            "Analyze today's fleet report",
            provider="openai",
            model="gpt-4o",
            project_tag="logistics-bot",
            simulate_if_unconfigured=True,
        )
        assert r1["telemetry"]["project_tag"] == "logistics-bot"

        r2 = ai.llm_chat(
            [{"role": "user", "content": "Help ticket #123"}],
            provider="openai",
            model="gpt-4o-mini",
            project_tag="support-bot",
            simulate_if_unconfigured=True,
        )
        assert r2["telemetry"]["project_tag"] == "support-bot"

        # Tighten budget cap below current spend -> next call MUST hit 402 + budget_cap alert
        http_client.put(
            "/api/v1/llm/budget",
            headers=hdr,
            json={"monthly_budget_usd": 0.00005, "alert_threshold_pct": 50.0, "hard_cap_enabled": True},
        )
        with pytest.raises(Exception):
            ai.llm.generate(
                "One more call exceeding budget",
                provider="openai",
                model="gpt-4o",
                project_tag="support-bot",
                simulate_if_unconfigured=True,
            )

    usage = http_client.get(f"/api/v1/llm/usage?project_id={pid}", headers=hdr)
    assert usage.status_code == 200
    tags = {t["project_tag"]: t for t in usage.json()["by_tag"]}
    assert "logistics-bot" in tags and "support-bot" in tags
    assert any("Budget" in (d["json"].get("text") or "") for d in dispatched)

    # Nested Stripe checkout.session.completed event with comma-space header format
    from config import settings

    monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", "whsec_nested_secret")
    stripe_event = json.dumps(
        {
            "id": "evt_test_1",
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": "cs_test_1",
                    "payment_status": "paid",
                    "client_reference_id": org_id,
                    "customer": "cus_stripe_99",
                    "subscription": "sub_stripe_99",
                    "metadata": {"org_id": org_id, "plan_id": "pro"},
                }
            },
        }
    ).encode("utf-8")
    import time as _time
    ts = str(int(_time.time()))
    sig = hmac.new(b"whsec_nested_secret", f"{ts}.".encode("utf-8") + stripe_event, hashlib.sha256).hexdigest()
    wh = http_client.post(
        "/api/v1/billing/webhook",
        content=stripe_event,
        headers={"Content-Type": "application/json", "Stripe-Signature": f"t={ts}, v1={sig}"},
    )
    assert wh.status_code == 200, wh.text
    assert wh.json()["plan_tier"] == "pro"


def test_scheduler_drift_alert_dispatch(isolated_env, monkeypatch):
    """Phase A: Scheduled drift breach dispatches Discord/Slack webhook alert cleanly."""
    http_client, _, _, _ = isolated_env

    proj = http_client.post("/api/v1/projects", json={"name": "Scheduled Drift Alert"}).json()
    pid = proj["id"]

    csv_lines = ["f1,f2,target"]
    for i in range(40):
        csv_lines.append(f"{float(i % 8)},{float((i * 2) % 5)},{'yes' if i % 2 == 0 else 'no'}")
    did = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("drift.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
    ).json()["id"]

    tr = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "target",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    run_data = wait_for_training_run(http_client, tr.get("id") or tr.get("training_run_id"))
    best = next(m for m in run_data["models"] if m["is_best"])
    dep = http_client.post(f"/api/v1/projects/{pid}/deploy", json={"model_artifact_id": best["id"]}).json()

    # Ingest shifted out-of-distribution inputs
    http_client.post(
        "/api/v1/ingest/telemetry-batch",
        headers={"Authorization": f"Bearer {dep['api_key']}"},
        json={
            "records": [{"input": {"f1": 999.0 + idx, "f2": -500.0}, "prediction": "yes", "latency_ms": 0.6} for idx in range(15)]
        },
    )

    alerts_sent = []

    class _FakeResp:
        status_code = 204
        text = ""

    async def _fake_post(self, url, json=None, **kwargs):
        alerts_sent.append(json)
        return _FakeResp()

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    ch = http_client.post(
        "/api/v1/alerts/channels",
        json={
            "name": "Discord Drift Ops",
            "channel_type": "discord",
            "webhook_url": "https://discord.com/api/webhooks/123/abc",
            "project_id": pid,
            "events": ["drift"],
        },
    )
    assert ch.status_code == 200

    sched = http_client.post(
        f"/api/v1/projects/{pid}/schedules",
        json={"name": "Nightly Drift Watch", "deployment_id": dep["id"], "dataset_id": did, "psi_threshold": 0.01, "interval_minutes": 60},
    )
    assert sched.status_code in (200, 201), sched.text
    job_id = sched.json()["id"]

    run_sched = http_client.post(f"/api/v1/schedules/{job_id}/run-now")
    assert run_sched.status_code == 200, run_sched.text
    assert any("Drift Alert" in (a.get("content") or "") for a in alerts_sent)


def test_alembic_upgrade_head_0002(tmp_path):
    """Phase A: Alembic migrations 0001 -> 0002 apply cleanly against fresh SQLite DB."""
    import os
    import pathlib
    import sqlite3
    import subprocess
    import sys

    db_file = tmp_path / "alembic_test_0002.db"
    core_dir = pathlib.Path(__file__).resolve().parents[1]
    run_env = os.environ.copy()
    run_env["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_file}"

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
    assert "alert_channels" in tables
    llm_cols = {r[1] for r in conn.execute("PRAGMA table_info(llm_request_logs)").fetchall()}
    assert "project_tag" in llm_cols
    art_cols = {r[1] for r in conn.execute("PRAGMA table_info(model_artifacts)").fetchall()}
    assert {"params_json", "decision_threshold", "label_map_json"}.issubset(art_cols)
    conn.close()


def test_alert_channel_ssrf_and_rbac_isolation(isolated_env):
    """Alert channels block SSRF private/loopback/metadata targets and enforce tenant & viewer RBAC."""
    http_client, _, _, _ = isolated_env

    # Register Org A admin
    org_a = http_client.post(
        "/api/v1/auth/register",
        json={"email": "admin-a@zedda.dev", "password": "Password123!", "org_name": "Org A"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}

    # SSRF targets MUST be rejected with 400
    for evil_url in (
        "http://127.0.0.1:8000/internal",
        "http://localhost:3000/hook",
        "http://169.254.169.254/latest/meta-data/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.5:8080/webhook",
    ):
        r = http_client.post(
            "/api/v1/alerts/channels",
            headers=hdr_a,
            json={"name": "SSRF Probe", "channel_type": "webhook", "webhook_url": evil_url},
        )
        assert r.status_code == 400, f"SSRF URL '{evil_url}' should fail with 400, got {r.status_code}"

    # Create valid channel in Org A + an unowned local channel
    local_ch = http_client.post(
        "/api/v1/alerts/channels",
        json={"name": "Local Dev", "channel_type": "slack", "webhook_url": "https://hooks.slack.com/services/T0/B0/LOC"},
    )
    assert local_ch.status_code == 200, local_ch.text
    local_id = local_ch.json()["id"]

    org_a_ch = http_client.post(
        "/api/v1/alerts/channels",
        headers=hdr_a,
        json={"name": "Org A Hook", "channel_type": "slack", "webhook_url": "https://hooks.slack.com/services/T1/B1/ORGA"},
    )
    assert org_a_ch.status_code == 200, org_a_ch.text
    org_a_ch_id = org_a_ch.json()["id"]

    # Invite a read-only viewer into Org A -> accept invite -> cannot create, test, or delete org-wide or project channels
    inv = http_client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_a,
        json={"email": "viewer-a@zedda.dev", "role": "viewer"},
    )
    assert inv.status_code in (200, 201), inv.text
    acc = http_client.post(
        "/api/v1/auth/orgs/invitations/accept",
        json={"token": inv.json()["invite_token"], "password": "Password123!"},
    )
    assert acc.status_code == 200, acc.text
    v_login = http_client.post(
        "/api/v1/auth/login",
        json={"email": "viewer-a@zedda.dev", "password": "Password123!"},
    ).json()
    hdr_viewer = {"Authorization": f"Bearer {v_login['access_token']}"}

    assert http_client.post(
        "/api/v1/alerts/channels",
        headers=hdr_viewer,
        json={"name": "Viewer Hook", "channel_type": "slack", "webhook_url": "https://hooks.slack.com/services/T1/B1/V"},
    ).status_code == 403
    assert http_client.post(f"/api/v1/alerts/channels/{org_a_ch_id}/test", headers=hdr_viewer).status_code == 403
    assert http_client.delete(f"/api/v1/alerts/channels/{org_a_ch_id}", headers=hdr_viewer).status_code == 403

    # Register Org B admin -> cannot list, test, or delete Org A's OR unowned local channels
    org_b = http_client.post(
        "/api/v1/auth/register",
        json={"email": "admin-b@zedda.dev", "password": "Password123!", "org_name": "Org B"},
    ).json()
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    b_list = http_client.get("/api/v1/alerts/channels", headers=hdr_b).json()
    assert b_list == []
    assert http_client.delete(f"/api/v1/alerts/channels/{org_a_ch_id}", headers=hdr_b).status_code == 403
    assert http_client.delete(f"/api/v1/alerts/channels/{local_id}", headers=hdr_b).status_code == 403

