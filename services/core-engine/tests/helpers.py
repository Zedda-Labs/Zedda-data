import asyncio
import pathlib
import shutil
import tempfile
import time
from contextlib import contextmanager

from fastapi.testclient import TestClient


def approve_suggested_types(client, dataset_id: str) -> str:
    """Profile a raw dataset and explicitly approve all unambiguous suggested conversions."""
    prof_res = client.post(f"/api/v1/datasets/{dataset_id}/profile")
    assert prof_res.status_code == 200, prof_res.text
    suggestions = prof_res.json().get("suggestedTypeConversions") or []
    convs = [
        {
            "column": s["column"],
            "target_type": s["suggestedType"],
            "date_format": s.get("suggestedFormat"),
        }
        for s in suggestions
        if not s.get("ambiguousDateOrder") and int(s.get("invalidCount") or 0) == 0
    ]
    if not convs:
        return dataset_id
    app_res = client.post(
        f"/api/v1/datasets/{dataset_id}/approve-types",
        json={"conversions": convs},
    )
    assert app_res.status_code == 200, app_res.text
    return app_res.json()["dataset_id"]
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


def wait_for_training_run(client, run_id: str, timeout: float = 90.0) -> dict:
    """Poll GET /api/v1/training/runs/{run_id} until completed or failed."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/training/runs/{run_id}")
        assert res.status_code == 200, res.text
        last = res.json()
        if last.get("status") in ("completed", "failed"):
            return last
        time.sleep(0.15)
    raise AssertionError(f"Training run {run_id} did not finish within {timeout}s; last={last}")


@contextmanager
def isolated_app_client(monkeypatch, prefix: str = "autosage_p2_"):
    """Spin up a FastAPI TestClient backed by an isolated SQLite DB and local storage."""
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=prefix))
    db_path = tmp_dir / "test.db"
    storage_dir = tmp_dir / "storage_data"
    storage_dir.mkdir(parents=True, exist_ok=True)

    from config import settings
    monkeypatch.setattr(settings, "HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")
    monkeypatch.setattr(settings, "ENABLE_SCHEDULER", False)
    monkeypatch.setattr(settings, "WORKER_MODE", "inline")
    monkeypatch.setattr(settings, "REDIS_URL", "")

    import database
    import main as main_mod

    asyncio.run(database.engine.dispose())
    test_engine = database.create_app_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)

    test_session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "AsyncSessionLocal", test_session_factory)
    monkeypatch.setattr(database, "_is_sqlite", True)

    try:
        with TestClient(main_mod.app) as client:
            yield client, test_engine, test_session_factory, storage_dir
    finally:
        asyncio.run(test_engine.dispose())
        shutil.rmtree(tmp_dir, ignore_errors=True)
