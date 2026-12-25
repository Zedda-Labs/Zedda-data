import pytest

from helpers import isolated_app_client


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p11_") as (client, _, _, storage_dir):
        yield client, storage_dir


def test_upload_rejects_missing_project(isolated_client):
    client, _ = isolated_client
    csv_bytes = b"age,fare,survived\n22,7.25,0\n38,71.28,1\n"
    res = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": "nonexistent_proj"},
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 404, res.text


def test_project_crud_upload_hydration_and_cascade_delete(isolated_client):
    client, storage_dir = isolated_client

    # 1. Create project
    create_res = client.post(
        "/api/v1/projects",
        json={"name": "Churn Alpha", "description": "Phase 1.1 persistence check"},
    )
    assert create_res.status_code == 201, create_res.text
    proj = create_res.json()
    project_id = proj["id"]
    assert proj["name"] == "Churn Alpha"
    assert proj["current_stage"] == "source"

    # 2. List projects
    list_res = client.get("/api/v1/projects")
    assert list_res.status_code == 200
    assert any(p["id"] == project_id for p in list_res.json())

    # 3. Upload CSV & verify unified local storage under storage_dir (not /tmp)
    csv_bytes = b"age,fare,survived\n22,7.25,0\n38,71.28,1\n26,7.92,1\n"
    up_res = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": project_id},
        files={"file": ("titanic_mini.csv", csv_bytes, "text/csv")},
    )
    assert up_res.status_code == 200, up_res.text
    ds = up_res.json()
    dataset_id = ds["id"]
    assert ds["row_count"] == 3
    assert ds["col_count"] == 3

    stored_parquets = list(storage_dir.rglob("*.parquet"))
    assert len(stored_parquets) == 1
    assert dataset_id in str(stored_parquets[0])

    # 4. Preview works from unified storage
    prev_res = client.get(f"/api/v1/datasets/{dataset_id}/preview?max_rows=10")
    assert prev_res.status_code == 200, prev_res.text
    assert prev_res.json()["total_rows"] == 3

    # 5. Update project name & stage
    patch_res = client.patch(
        f"/api/v1/projects/{project_id}",
        json={"name": "Churn Beta", "current_stage": "profile"},
    )
    assert patch_res.status_code == 200, patch_res.text
    assert patch_res.json()["name"] == "Churn Beta"
    assert patch_res.json()["current_stage"] == "profile"

    # 6. Full project hydration restores project + datasets (survives browser refresh)
    detail_res = client.get(f"/api/v1/projects/{project_id}")
    assert detail_res.status_code == 200, detail_res.text
    detail = detail_res.json()
    assert detail["project"]["name"] == "Churn Beta"
    assert detail["project"]["current_stage"] == "profile"
    assert len(detail["datasets"]) == 1
    assert detail["datasets"][0]["id"] == dataset_id

    # 7. Delete project cascades DB rows and removes parquet artifact
    del_res = client.delete(f"/api/v1/projects/{project_id}")
    assert del_res.status_code == 200, del_res.text
    assert del_res.json()["deleted"] is True
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404
    assert list(storage_dir.rglob("*.parquet")) == []
