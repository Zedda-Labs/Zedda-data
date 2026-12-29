import pytest

from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p21_") as (client, _, _, _):
        yield client


def _build_classification_csv(rows: int = 80) -> bytes:
    lines = ["age,income,score,churn"]
    for i in range(rows):
        age = 20 + (i % 45)
        income = 30000 + (i * 750) % 70000
        score = round(0.1 + ((i % 20) / 20.0) * 0.85, 3)
        churn = "yes" if (age > 38 and score < 0.45) or (income < 42000) else "no"
        lines.append(f"{age},{income},{score},{churn}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_governance_registry_gates_stage_predict_rollback_and_feedback(isolated_client):
    """Test Model Registry versioning, promotion gate enforcement, stage inference, rollback, and feedback."""
    client = isolated_client

    proj = client.post("/api/v1/projects", json={"name": "Governance Suite"}).json()
    project_id = proj["id"]

    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": project_id},
        files={"file": ("churn.csv", _build_classification_csv(), "text/csv")},
    )
    assert up.status_code == 200, up.text
    dataset_id = approve_suggested_types(client, up.json()["id"])

    start_res = client.post(
        f"/api/v1/training/{project_id}/run",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 3,
        },
    )
    assert start_res.status_code == 202, start_res.text
    run_data = wait_for_training_run(client, start_res.json()["id"])
    assert run_data["status"] == "completed", run_data

    trained = [m for m in run_data["models"] if m["status"] == "trained"]
    assert len(trained) >= 2
    model_a, model_b = trained[0], trained[1]

    # 1. Register first version into Staging
    reg1 = client.post(
        f"/api/v1/projects/{project_id}/registry/register",
        json={
            "model_artifact_id": model_a["id"],
            "registered_model_name": "ChurnChampion",
            "initial_stage": "staging",
            "actor": "ml-engineer",
        },
    )
    assert reg1.status_code == 200, reg1.text
    v1_id = reg1.json()["version"]["id"]
    assert reg1.json()["version"]["version"] == 1
    assert reg1.json()["version"]["stage"] == "staging"
    staging_key = reg1.json()["deployment"]["api_key"]

    # Stage inference against staging works
    pred_stage = client.post(
        "/api/v1/inference/predict",
        headers={"Authorization": f"Bearer {staging_key}"},
        json={
            "project_id": project_id,
            "model_name": "ChurnChampion",
            "stage": "staging",
            "features": {"age": 48, "income": 35000, "score": 0.25},
        },
    )
    assert pred_stage.status_code == 200, pred_stage.text
    assert pred_stage.json()["stage"] == "staging"
    assert pred_stage.json()["prediction"] in ("yes", "no")

    # 2. Promoting unapproved v1 to production MUST fail with 422
    blocked = client.post(
        f"/api/v1/registry/versions/{v1_id}/promote",
        json={"target_stage": "production", "actor": "release-bot", "force": False},
    )
    assert blocked.status_code == 422, blocked.text
    assert "approvalGate" in str(blocked.json())

    # Force without audit reason MUST also fail with 422
    blocked_force = client.post(
        f"/api/v1/registry/versions/{v1_id}/promote",
        json={"target_stage": "production", "actor": "release-bot", "force": True, "reason": "  "},
    )
    assert blocked_force.status_code == 422

    # 3. Approve & promote v1 -> Production
    app1 = client.post(
        f"/api/v1/registry/versions/{v1_id}/approve",
        json={"approved": True, "actor": "lead-reviewer", "notes": "Validated confusion matrix"},
    )
    assert app1.status_code == 200, app1.text
    assert app1.json()["version"]["isApproved"] is True

    prom1 = client.post(
        f"/api/v1/registry/versions/{v1_id}/promote",
        json={"target_stage": "production", "actor": "release-bot", "force": False},
    )
    assert prom1.status_code == 200, prom1.text
    assert prom1.json()["version"]["stage"] == "production"
    prod1_dep_id = prom1.json()["deployment"]["id"]
    prod1_key = prom1.json()["deployment"]["api_key"]

    # Stage inference against production works and returns prediction_id
    pred_prod = client.post(
        "/api/v1/inference/predict",
        headers={"Authorization": f"Bearer {prod1_key}"},
        json={
            "project_id": project_id,
            "model_name": "ChurnChampion",
            "stage": "production",
            "features": {"age": 48, "income": 35000, "score": 0.25},
        },
    )
    assert pred_prod.status_code == 200, pred_prod.text
    prod_body = pred_prod.json()
    assert prod_body["stage"] == "production"
    assert prod_body["prediction_id"]

    # 4. Submit ground-truth feedback linked to prediction_id
    fb_res = client.post(
        f"/api/v1/deployments/{prod1_dep_id}/feedback",
        json={
            "prediction_log_id": prod_body["prediction_id"],
            "actual_value": prod_body["prediction"],
            "source": "sdk",
        },
    )
    assert fb_res.status_code == 200, fb_res.text
    assert fb_res.json()["isCorrect"] is True

    # 5. Register v2 -> Staging, force-promote (with documented reason if overfit) or approve & promote -> archives v1
    reg2 = client.post(
        f"/api/v1/projects/{project_id}/registry/register",
        json={
            "model_artifact_id": model_b["id"],
            "registered_model_name": "ChurnChampion",
            "initial_stage": "staging",
        },
    )
    assert reg2.status_code == 200, reg2.text
    v2_id = reg2.json()["version"]["id"]
    assert reg2.json()["version"]["version"] == 2

    client.post(f"/api/v1/registry/versions/{v2_id}/approve", json={"approved": True, "actor": "lead-reviewer"})
    prom2 = client.post(
        f"/api/v1/registry/versions/{v2_id}/promote",
        json={"target_stage": "production", "actor": "release-bot", "force": True, "reason": "Challenger promotion test"},
    )
    assert prom2.status_code == 200, prom2.text

    # Check registry state: v2=production, v1=archived
    reg_list = client.get(f"/api/v1/projects/{project_id}/registry")
    assert reg_list.status_code == 200, reg_list.text
    reg_data = reg_list.json()
    versions = {v["id"]: v for v in reg_data["registeredModels"][0]["versions"]}
    assert versions[v2_id]["stage"] == "production"
    assert versions[v1_id]["stage"] == "archived"

    # 6. Rollback Production back to v1
    rb = client.post(
        f"/api/v1/registry/versions/{v1_id}/rollback",
        json={"target_stage": "production", "actor": "oncall-sre", "reason": "Latency regression on v2"},
    )
    assert rb.status_code == 200, rb.text

    reg_after = client.get(f"/api/v1/projects/{project_id}/registry").json()
    versions_after = {v["id"]: v for v in reg_after["registeredModels"][0]["versions"]}
    assert versions_after[v1_id]["stage"] == "production"
    assert versions_after[v2_id]["stage"] == "archived"

    actions = {a["action"] for a in reg_after["auditLogs"]}
    assert {"registered", "approved", "promoted_production", "archived", "rollback", "feedback_logged"}.issubset(actions)
    assert reg_after["feedbackSummary"]["accuracy"] == 1.0

    # Verify hydration endpoint carries registry & audit logs cleanly
    detail = client.get(f"/api/v1/projects/{project_id}")
    assert detail.status_code == 200
    assert len(detail.json()["registered_models"]) == 1
    assert len(detail.json()["audit_logs"]) >= 5
