import asyncio
import importlib
import pathlib
import tempfile
import shutil

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def isolated_client(monkeypatch):
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="autosage_p11_"))
    db_path = tmp_dir / "test.db"
    storage_dir = tmp_dir / "storage_data"
    storage_dir.mkdir(parents=True, exist_ok=True)

    from config import settings
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(storage_dir))
    # Force local storage fallback cleanly without waiting on MinIO
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "http://127.0.0.1:19999")

    import database
    import main as main_mod

    # Recreate engine bound to the temporary SQLite file
    asyncio.run(database.engine.dispose())
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
    from sqlalchemy.pool import StaticPool
    from sqlalchemy import event

    test_engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        echo=False,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine.sync_engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    database.engine = test_engine
    database.AsyncSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    try:
        with TestClient(main_mod.app) as client:
            yield client, storage_dir
    finally:
        asyncio.run(test_engine.dispose())
        shutil.rmtree(tmp_dir, ignore_errors=True)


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
