import asyncio
import pathlib
import shutil
import tempfile
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="autosage_p15_"))
    db_path = tmp_dir / "test.db"
    storage_dir = tmp_dir / "storage_data"
    storage_dir.mkdir(parents=True, exist_ok=True)

    from config import settings
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")

    import database
    import main as main_mod
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
    from sqlalchemy.pool import StaticPool
    from sqlalchemy import event

    asyncio.run(database.engine.dispose())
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
            yield client
    finally:
        asyncio.run(test_engine.dispose())
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_async_training_non_blocking_polling_and_failure_status(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "AsyncTrainP15"}).json()["id"]

    rng = np.random.default_rng(77)
    lines = ["x1,x2,target"]
    for i in range(60):
        x1 = float(i)
        x2 = float(rng.normal(0, 1))
        t = "high" if x1 > 30 else "low"
        lines.append(f"{x1},{x2:.3f},{t}")

    ds_id = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("async.csv", "\n".join(lines).encode(), "text/csv")},
    ).json()["id"]

    # 1. Start training — must return non-blocking 202 quickly with queued/running status
    t0 = time.monotonic()
    res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": ds_id,
            "target_column": "target",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    elapsed = time.monotonic() - t0
    assert res.status_code == 202, res.text
    assert elapsed < 3.0, f"Training POST blocked for {elapsed:.2f}s"
    queued = res.json()
    assert queued["status"] in ("queued", "running")

    # 2. Event loop stays responsive (/health returns 200 right away while training runs)
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    # 3. Poll until completion
    finished = wait_for_training_run(client, queued["id"])
    assert finished["status"] == "completed", finished
    assert len(finished["models"]) >= 3
    assert any(m["is_best"] for m in finished["models"])

    # 4. Bad target column queues 202 and records clean 'failed' status + error message
    bad_res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": ds_id,
            "target_column": "does_not_exist",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    assert bad_res.status_code == 202, bad_res.text
    failed = wait_for_training_run(client, bad_res.json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"] and "does_not_exist" in failed["error"]
