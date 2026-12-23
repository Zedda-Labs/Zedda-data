import pytest

from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec04_") as env:
        yield env


def _csv_bytes() -> bytes:
    lines = ["x1,x2,y"]
    for i in range(40):
        x1 = float(i % 10)
        x2 = float((i * 3) % 7)
        y = "yes" if (x1 + x2) > 7.5 else "no"
        lines.append(f"{x1},{x2},{y}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_stage_predict_and_batch_enforce_auth_stage_status_and_project(isolated_env):
    """SEC-04: Enforce auth, stage scoping, active status, and project isolation on /inference/predict and /predict-batch."""
    client, _, _, _ = isolated_env

    # Org A and Org B users
    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "sec04-a@example.com", "password": "Password123!", "org_name": "Sec04 Org A"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "sec04-b@example.com", "password": "Password123!", "org_name": "Sec04 Org B"},
    ).json()
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    proj_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "Sec04 A"}).json()
    pid_a = proj_a["id"]
    proj_b = client.post("/api/v1/projects", headers=hdr_b, json={"name": "Sec04 B"}).json()
    pid_b = proj_b["id"]

    up = client.post(
        "/api/v1/datasets/upload",
        headers=hdr_a,
        data={"project_id": pid_a},
        files={"file": ("data.csv", _csv_bytes(), "text/csv")},
    )
    assert up.status_code == 200
    tr = client.post(
        f"/api/v1/training/{pid_a}/run?wait=true",
        headers=hdr_a,
        json={
            "dataset_id": up.json()["id"],
            "target_column": "y",
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    )
    assert tr.status_code == 202
    best_id = next(m["id"] for m in tr.json()["models"] if m["is_best"])

    # Deploy v1 to production, then deploy v2 to production (retiring v1), plus deploy v3 to staging
    dep_v1 = client.post(
        f"/api/v1/projects/{pid_a}/deploy",
        headers=hdr_a,
        json={"model_artifact_id": best_id, "stage": "production"},
    ).json()
    retired_prod_key = dep_v1["api_key"]

    dep_v2 = client.post(
        f"/api/v1/projects/{pid_a}/deploy",
        headers=hdr_a,
        json={"model_artifact_id": best_id, "stage": "production"},
    ).json()
    active_prod_key = dep_v2["api_key"]

    dep_staging = client.post(
        f"/api/v1/projects/{pid_a}/deploy",
        headers=hdr_a,
        json={"model_artifact_id": best_id, "stage": "staging"},
    ).json()
    active_staging_key = dep_staging["api_key"]

    # Also deploy a model in Org B
    up_b = client.post(
        "/api/v1/datasets/upload",
        headers=hdr_b,
        data={"project_id": pid_b},
        files={"file": ("data_b.csv", _csv_bytes(), "text/csv")},
    ).json()
    tr_b = client.post(
        f"/api/v1/training/{pid_b}/run?wait=true",
        headers=hdr_b,
        json={
            "dataset_id": up_b["id"],
            "target_column": "y",
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    best_b = next(m["id"] for m in tr_b["models"] if m["is_best"])
    dep_b = client.post(
        f"/api/v1/projects/{pid_b}/deploy",
        headers=hdr_b,
        json={"model_artifact_id": best_b, "stage": "production"},
    ).json()
    org_b_prod_key = dep_b["api_key"]

    single_payload = {"project_id": pid_a, "stage": "production", "features": {"x1": 8.0, "x2": 5.0}}
    batch_payload = {"project_id": pid_a, "stage": "production", "records": [{"x1": 8.0, "x2": 5.0}]}

    for path, body in (("/api/v1/inference/predict", single_payload), ("/api/v1/inference/predict-batch", batch_payload)):
        # 1. Missing Authorization -> 401
        assert client.post(path, json=body).status_code == 401

        # 2. Malformed / invalid token -> 401 / 403
        assert client.post(path, json=body, headers={"Authorization": "Basic abc"}).status_code == 401
        assert client.post(path, json=body, headers={"Authorization": "Bearer sec_live_invalid"}).status_code == 403
        assert client.post(path, json=body, headers={"Authorization": "Bearer not-a-valid-jwt"}).status_code == 401

        # 3. Cross-project / cross-org credentials -> 403
        assert client.post(path, json=body, headers={"Authorization": f"Bearer {org_b_prod_key}"}).status_code == 403
        assert client.post(path, json=body, headers=hdr_b).status_code == 403

        # 4. Retired deployment key -> 403
        assert client.post(path, json=body, headers={"Authorization": f"Bearer {retired_prod_key}"}).status_code == 403

        # 5. Staging key against production -> 403
        assert client.post(path, json=body, headers={"Authorization": f"Bearer {active_staging_key}"}).status_code == 403

        # 6. Valid active production key -> 200
        ok_key = client.post(path, json=body, headers={"Authorization": f"Bearer {active_prod_key}"})
        assert ok_key.status_code == 200, ok_key.text
        assert ok_key.json()["stage"] == "production"

        # 7. Valid authorized Org A user JWT -> 200
        ok_user = client.post(path, json=body, headers=hdr_a)
        assert ok_user.status_code == 200, ok_user.text

    # Staging key still works on staging stage
    ok_stg = client.post(
        "/api/v1/inference/predict",
        json={"project_id": pid_a, "stage": "staging", "features": {"x1": 8.0, "x2": 5.0}},
        headers={"Authorization": f"Bearer {active_staging_key}"},
    )
    assert ok_stg.status_code == 200
    assert ok_stg.json()["stage"] == "staging"
