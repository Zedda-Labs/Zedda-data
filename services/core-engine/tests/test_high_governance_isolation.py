import gzip
import json
import pytest

from config import settings
from helpers import isolated_app_client


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_auth05_") as env:
        yield env


def _csv_bytes() -> bytes:
    lines = ["age,income,score,churn"]
    for i in range(40):
        age = 22 + (i % 40)
        income = 32000 + (i * 900) % 60000
        score = round(0.15 + (i % 15) * 0.05, 3)
        churn = "yes" if (age > 40 and score < 0.5) else "no"
        lines.append(f"{age},{income},{score},{churn}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_governance_identity_separation_unowned_isolation_and_viewer_telemetry(isolated_env, monkeypatch):
    """AUTH-05: Server-derived actor, separation of duties in prod, unowned project isolation, viewer telemetry 403."""
    client, _, _, _ = isolated_env

    # Create unowned local project in development mode + register a model there
    local_proj = client.post("/api/v1/projects", json={"name": "Local Workbench Unowned"}).json()
    local_pid = local_proj["id"]
    local_ds = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": local_pid},
        files={"file": ("local.csv", _csv_bytes(), "text/csv")},
    ).json()["id"]
    local_tr = client.post(
        f"/api/v1/training/{local_pid}/run?wait=true",
        json={
            "dataset_id": local_ds,
            "target_column": "churn",
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    local_art = next(m["id"] for m in local_tr["models"] if m["is_best"])
    local_reg = client.post(
        f"/api/v1/projects/{local_pid}/registry/register",
        json={
            "model_artifact_id": local_art,
            "registered_model_name": "SharedSecretModel",
            "initial_stage": "staging",
            "actor": "spoofed-local-admin",
        },
    )
    assert local_reg.status_code == 200, local_reg.text
    # Spoofed actor ignored even in local dev
    assert local_reg.json()["version"]["promotedBy"] == "local-workspace"

    # Provision Org A (Admin + Data Scientist + Viewer)
    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "admin-a@org.io", "password": "Password123!", "org_name": "Org A"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}

    for mail, role in [("ds-a@org.io", "data_scientist"), ("viewer-a@org.io", "viewer")]:
        inv = client.post(
            "/api/v1/auth/orgs/invite",
            headers=hdr_a,
            json={"email": mail, "role": role},
        ).json()
        client.post(
            "/api/v1/auth/orgs/invitations/accept",
            json={"token": inv["invite_token"], "password": "Password123!"},
        )
    ds_tok = client.post("/api/v1/auth/login", json={"email": "ds-a@org.io", "password": "Password123!"}).json()["access_token"]
    viewer_tok = client.post("/api/v1/auth/login", json={"email": "viewer-a@org.io", "password": "Password123!"}).json()["access_token"]
    hdr_ds = {"Authorization": f"Bearer {ds_tok}"}
    hdr_viewer = {"Authorization": f"Bearer {viewer_tok}"}

    # 1. Cross-org access to unowned local project AND its registered model MUST fail (403)
    assert client.get(f"/api/v1/projects/{local_pid}", headers=hdr_a).status_code == 403
    assert client.get("/api/v1/registry/resolve?model=SharedSecretModel&stage=staging", headers=hdr_a).status_code == 403

    # Also test production mode blocks anonymous unowned project & model access (401)
    with monkeypatch.context() as mp:
        mp.setattr(settings, "ENV", "production")
        assert client.get(f"/api/v1/projects/{local_pid}").status_code == 401
        assert client.get("/api/v1/registry/resolve?model=SharedSecretModel&stage=staging").status_code == 401

    # 2. Org A project setup: DS trains, registers, and tries to spoof actor + self-approve in production
    pid_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "Org A Prod"}).json()["id"]
    ds_up = client.post(
        "/api/v1/datasets/upload",
        headers=hdr_ds,
        data={"project_id": pid_a},
        files={"file": ("a.csv", _csv_bytes(), "text/csv")},
    ).json()["id"]
    tr_a = client.post(
        f"/api/v1/training/{pid_a}/run?wait=true",
        headers=hdr_ds,
        json={
            "dataset_id": ds_up,
            "target_column": "churn",
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    art_a = next(m["id"] for m in tr_a["models"] if m["is_best"])

    reg_a = client.post(
        f"/api/v1/projects/{pid_a}/registry/register",
        headers=hdr_ds,
        json={
            "model_artifact_id": art_a,
            "registered_model_name": "OrgAModel",
            "initial_stage": "staging",
            "actor": "spoofed-ceo@org.io",
        },
    )
    assert reg_a.status_code == 200, reg_a.text
    mv_id = reg_a.json()["version"]["id"]
    dep_id = reg_a.json()["deployment"]["id"]
    assert reg_a.json()["version"]["promotedBy"] == "ds-a@org.io"
    assert reg_a.json()["version"]["registeredBy"] == "ds-a@org.io"

    # Spoofed actor does not enter audit log
    logs_before = client.get(f"/api/v1/projects/{pid_a}/registry", headers=hdr_ds).json()["auditLogs"]
    assert all(log["actor"] != "spoofed-ceo@org.io" for log in logs_before)
    assert any(log["actor"] == "ds-a@org.io" for log in logs_before)

    # In production mode: self-approval MUST be blocked for ds-a@org.io even with spoofed actor or override
    with monkeypatch.context() as mp:
        mp.setattr(settings, "ENV", "production")
        self_app = client.post(
            f"/api/v1/registry/versions/{mv_id}/approve",
            headers=hdr_ds,
            json={"approved": True, "actor": "other-reviewer@org.io", "override": True, "reason": "self-ok"},
        )
        assert self_app.status_code == 403

        # Independent reviewer (Admin) approves cleanly -> allowed!
        admin_app = client.post(
            f"/api/v1/registry/versions/{mv_id}/approve",
            headers=hdr_a,
            json={"approved": True, "actor": "spoofed@evil.com", "notes": "Peer reviewed"},
        )
        assert admin_app.status_code == 200, admin_app.text
        assert admin_app.json()["version"]["approvedBy"] == "admin-a@org.io"

        # Register v2 by admin-a; self-approval blocked WITHOUT override+reason, allowed WITH explicit admin override+reason
        reg_v2 = client.post(
            f"/api/v1/projects/{pid_a}/registry/register",
            headers=hdr_a,
            json={"model_artifact_id": art_a, "registered_model_name": "OrgAModel", "initial_stage": "draft"},
        ).json()
        mv2_id = reg_v2["version"]["id"]
        assert client.post(
            f"/api/v1/registry/versions/{mv2_id}/approve",
            headers=hdr_a,
            json={"approved": True},
        ).status_code == 403
        assert client.post(
            f"/api/v1/registry/versions/{mv2_id}/approve",
            headers=hdr_a,
            json={"approved": True, "override": True, "reason": "Emergency hotfix peer unavailable"},
        ).status_code == 200

    # 3. Viewer role CANNOT ingest telemetry (must return 403)
    tel_payload = json.dumps({
        "deployment_id": dep_id,
        "records": [{"input": {"age": 30, "income": 50000, "score": 0.4}, "prediction": "no", "latency_ms": 2.0}],
    }).encode("utf-8")
    viewer_tel = client.post(
        "/api/v1/ingest/telemetry-batch",
        headers={**hdr_viewer, "Content-Type": "application/json"},
        content=tel_payload,
    )
    assert viewer_tel.status_code == 403

    # Data Scientist / Writer CAN ingest telemetry cleanly
    ds_tel = client.post(
        "/api/v1/ingest/telemetry-batch",
        headers={**hdr_ds, "Content-Type": "application/json", "Content-Encoding": "gzip"},
        content=gzip.compress(tel_payload),
    )
    assert ds_tel.status_code == 200, ds_tel.text
    assert ds_tel.json()["ingested"] == 1
