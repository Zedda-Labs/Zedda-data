import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

from config import Settings, settings
import main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ZEDDA_PKG_DIR = REPO_ROOT / "packages" / "zedda-data"
SDK_PKG_DIR = REPO_ROOT / "packages" / "sdk-python"
for _p in (str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zedda_data import cli  # noqa: E402


def test_config_rejects_non_local_host_without_auth_and_allows_localhost(tmp_path, monkeypatch):
    # Default code bind host (ignoring developer .env) must be local 127.0.0.1
    local_settings = Settings(_env_file=None, ENV="development")
    assert local_settings.HOST == "127.0.0.1"
    local_settings.validate_network_security()

    for bad_host in ("0.0.0.0", "::", "192.168.1.50", "10.0.0.2", ""):
        s = Settings(_env_file=None, ENV="development", HOST=bad_host, REQUIRE_AUTH=False)
        with pytest.raises(RuntimeError, match="non-local|auth|REQUIRE_AUTH"):
            s.validate_network_security()

    # Non-local host with REQUIRE_AUTH=True but weak placeholder SECRET_KEY must also fail
    s_weak = Settings(
        _env_file=None,
        ENV="development",
        HOST="0.0.0.0",
        REQUIRE_AUTH=True,
        SECRET_KEY="change-me-to-a-long-random-secret-key",
    )
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        s_weak.validate_network_security()

    # Non-local host WITH REQUIRE_AUTH=True and strong SECRET_KEY succeeds
    s_ok = Settings(
        _env_file=None,
        ENV="development",
        HOST="0.0.0.0",
        REQUIRE_AUTH=True,
        SECRET_KEY="a-strong-random-non-default-jwt-secret-key-for-network",
    )
    s_ok.validate_network_security()

    # App lifespan enforces network security even outside ENV=production
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "HOST", "0.0.0.0")
    monkeypatch.setattr(settings, "REQUIRE_AUTH", False)
    with pytest.raises(RuntimeError, match="non-local|auth|REQUIRE_AUTH"):
        with TestClient(main.app):
            pass


def test_cli_non_local_host_requires_auth_or_refuses_while_localhost_works(tmp_path, monkeypatch):
    import os

    saved_env = os.environ.copy()
    captured_runs = []

    def _fake_uvicorn_run(app_str, **kwargs):
        captured_runs.append((app_str, kwargs, os.environ.get("REQUIRE_AUTH"), os.environ.get("HOST")))

    monkeypatch.setitem(sys.modules, "uvicorn", type("FakeUvicorn", (), {"run": staticmethod(_fake_uvicorn_run)}))
    monkeypatch.setattr(cli, "is_port_available", lambda host, port: True)
    monkeypatch.setattr(cli, "run_migrations", lambda engine_dir, db_url: None)

    try:
        # 1. Non-local host with explicit REQUIRE_AUTH=false -> refuse to start (rc == 1)
        os.environ["REQUIRE_AUTH"] = "false"
        rc_refuse = cli.main(["start", "--host", "0.0.0.0", "--port", "8911", "--data-dir", str(tmp_path / "d1"), "--no-browser"])
        assert rc_refuse == 1
        assert captured_runs == []

        # 2. Non-local host with unset REQUIRE_AUTH -> requires login (enables REQUIRE_AUTH="true")
        os.environ.pop("REQUIRE_AUTH", None)
        os.environ.pop("SECRET_KEY", None)
        rc_net = cli.main(["start", "--host", "0.0.0.0", "--port", "8912", "--data-dir", str(tmp_path / "d2"), "--no-browser"])
        assert rc_net == 0
        assert captured_runs[-1][2] == "true"
        assert captured_runs[-1][3] == "0.0.0.0"

        # 3. Local 127.0.0.1 keeps working without forcing login
        os.environ.pop("REQUIRE_AUTH", None)
        rc_local = cli.main(["start", "--host", "127.0.0.1", "--port", "8913", "--data-dir", str(tmp_path / "d3"), "--no-browser"])
        assert rc_local == 0
        assert captured_runs[-1][2] in (None, "false", "")
        assert captured_runs[-1][3] == "127.0.0.1"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
