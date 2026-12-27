import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

from config import settings
import main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ZEDDA_PKG_DIR = REPO_ROOT / "packages" / "zedda-data"
SDK_PKG_DIR = REPO_ROOT / "packages" / "sdk-python"
for _p in (str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zedda_data import cli  # noqa: E402


def test_core_engine_lifespan_aborts_on_database_setup_failure(monkeypatch):
    async def _broken_create_tables():
        raise RuntimeError("simulated database schema initialization failure")

    monkeypatch.setattr(settings, "HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(main, "create_tables", _broken_create_tables)

    with pytest.raises(RuntimeError, match="Database setup failed"):
        with TestClient(main.app):
            pass


def test_cli_start_aborts_with_error_when_migrations_fail(tmp_path, monkeypatch, capsys):
    import os

    saved_env = os.environ.copy()
    called_uvicorn = []

    def _boom_migrations(engine_dir, db_url):
        raise RuntimeError("simulated alembic upgrade error")

    def _fake_uvicorn_run(*args, **kwargs):
        called_uvicorn.append((args, kwargs))

    monkeypatch.setattr(cli, "is_port_available", lambda host, port: True)
    monkeypatch.setattr(cli, "run_migrations", _boom_migrations)
    monkeypatch.setitem(sys.modules, "uvicorn", type("FakeUvicorn", (), {"run": staticmethod(_fake_uvicorn_run)}))

    try:
        rc = cli.main(["start", "--host", "127.0.0.1", "--port", "8921", "--data-dir", str(tmp_path / "mfail"), "--no-browser"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "migration failed" in captured.err.lower()
        assert called_uvicorn == []
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
