import pytest

from helpers import isolated_app_client


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec05_") as env:
        yield env


def _ts_csv() -> bytes:
    lines = ["dt,val,x2,target"]
    for i in range(30):
        day = f"2026-01-{(i % 28) + 1:02d}"
        val = 10.0 + i * 2.5
        x2 = float((i * 3) % 7)
        target = "yes" if i % 2 == 0 else "no"
        lines.append(f"{day},{val},{x2},{target}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_all_eight_idor_endpoints_enforce_tenant_isolation_and_rbac(isolated_env, monkeypatch):
    """SEC-05: Org A vs Org B, anonymous, viewer, and owner checks across all 8 SEC-05 endpoints."""
    client, _, _, _ = isolated_env
    from config import settings

    # Provision Org A (admin + viewer) and Org B (admin)
    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "sec05-a@example.com", "password": "Password123!", "org_name": "Sec05 Org A"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}

    inv = client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_a,
        json={"email": "sec05-viewer@example.com", "role": "viewer"},
    ).json()
    client.post(
        "/api/v1/auth/orgs/invitations/accept",
        json={"token": inv["invite_token"], "password": "Password123!"},
    )
    viewer_tok = client.post(
        "/api/v1/auth/login",
        json={"email": "sec05-viewer@example.com", "password": "Password123!"},
    ).json()["access_token"]
    hdr_viewer = {"Authorization": f"Bearer {viewer_tok}"}

    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "sec05-b@example.com", "password": "Password123!", "org_name": "Sec05 Org B"},
    ).json()
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    # Create Org A project, dataset, dashboard, training run, deployment
    pid_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "Org A Project"}).json()["id"]
    ds_a = client.post(
        "/api/v1/datasets/upload",
        headers=hdr_a,
        data={"project_id": pid_a},
        files={"file": ("ts.csv", _ts_csv(), "text/csv")},
    ).json()["id"]

    dash_a = client.post(
        f"/api/v1/projects/{pid_a}/dashboards",
        headers=hdr_a,
        json={"name": "A Board", "layout": {"widgets": []}},
    ).json()["id"]

    tr_a = client.post(
        f"/api/v1/training/{pid_a}/run?wait=true",
        headers=hdr_a,
        json={
            "dataset_id": ds_a,
            "target_column": "target",
            "feature_columns": ["val", "x2"],
            "problem_type": "classification",
            "cv_folds": 2,
            "include_neural_network": False,
        },
    ).json()
    best_a = next(m["id"] for m in tr_a["models"] if m["is_best"])
    dep_a = client.post(
        f"/api/v1/projects/{pid_a}/deploy",
        headers=hdr_a,
        json={"model_artifact_id": best_a, "stage": "production"},
    ).json()
    dep_id = dep_a["id"]

    # Anonymous against Org A fails (401) even when REQUIRE_AUTH=False, and under REQUIRE_AUTH=True
    for req_auth in (False, True):
        monkeypatch.setattr(settings, "REQUIRE_AUTH", req_auth)
        assert client.get(f"/api/v1/datasets/{ds_a}/time-series?date_column=dt&value_column=val").status_code == 401
        assert client.get(f"/api/v1/datasets/{ds_a}/auto-clean-steps").status_code == 401
        assert client.get(f"/api/v1/projects/{pid_a}/deployments").status_code == 401
        assert client.get(f"/api/v1/deployments/{dep_id}/feedback").status_code == 401
        assert client.delete(f"/api/v1/dashboards/{dash_a}").status_code == 401
        assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/rollback").status_code == 401
        assert client.post(f"/api/v1/deployments/{dep_id}/feedback", json={"actual_value": "yes"}).status_code == 401
        assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/drift").status_code == 401

    monkeypatch.setattr(settings, "REQUIRE_AUTH", False)

    # Cross-tenant Org B MUST get 403 on all 8 endpoints
    assert client.get(f"/api/v1/datasets/{ds_a}/time-series?date_column=dt&value_column=val", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/datasets/{ds_a}/auto-clean-steps", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/projects/{pid_a}/deployments", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/deployments/{dep_id}/feedback", headers=hdr_b).status_code == 403
    assert client.delete(f"/api/v1/dashboards/{dash_a}", headers=hdr_b).status_code == 403
    assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/rollback", headers=hdr_b).status_code == 403
    assert client.post(f"/api/v1/deployments/{dep_id}/feedback", headers=hdr_b, json={"actual_value": "yes"}).status_code == 403
    assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/drift", headers=hdr_b).status_code == 403

    # Viewer in Org A: reads succeed (200), writes blocked (403)
    assert client.get(f"/api/v1/datasets/{ds_a}/time-series?date_column=dt&value_column=val", headers=hdr_viewer).status_code == 200
    assert client.get(f"/api/v1/datasets/{ds_a}/auto-clean-steps", headers=hdr_viewer).status_code == 200
    assert client.get(f"/api/v1/projects/{pid_a}/deployments", headers=hdr_viewer).status_code == 200
    assert client.get(f"/api/v1/deployments/{dep_id}/feedback", headers=hdr_viewer).status_code == 200

    assert client.delete(f"/api/v1/dashboards/{dash_a}", headers=hdr_viewer).status_code == 403
    assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/rollback", headers=hdr_viewer).status_code == 403
    assert client.post(f"/api/v1/deployments/{dep_id}/feedback", headers=hdr_viewer, json={"actual_value": "yes"}).status_code == 403
    assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/drift", headers=hdr_viewer).status_code == 403

    # Authorized Org A admin succeeds on all 8 endpoints
    assert client.get(f"/api/v1/datasets/{ds_a}/time-series?date_column=dt&value_column=val", headers=hdr_a).status_code == 200
    assert client.get(f"/api/v1/datasets/{ds_a}/auto-clean-steps", headers=hdr_a).status_code == 200
    assert client.get(f"/api/v1/projects/{pid_a}/deployments", headers=hdr_a).status_code == 200
    assert client.post(f"/api/v1/deployments/{dep_id}/feedback", headers=hdr_a, json={"actual_value": "yes"}).status_code == 200
    assert client.get(f"/api/v1/deployments/{dep_id}/feedback", headers=hdr_a).status_code == 200
    assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/drift", headers=hdr_a).status_code == 200
    assert client.post(f"/api/v1/projects/{pid_a}/deployments/{dep_id}/rollback", headers=hdr_a).status_code == 200
    assert client.delete(f"/api/v1/dashboards/{dash_a}", headers=hdr_a).status_code == 200
