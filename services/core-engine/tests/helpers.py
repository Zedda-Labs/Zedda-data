import asyncio
import pathlib
import shutil
import tempfile
import time
from contextlib import contextmanager

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool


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
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")

    import database
    import main as main_mod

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
