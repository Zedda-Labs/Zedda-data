import os
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ZEDDA_PKG_DIR = REPO_ROOT / "packages" / "zedda-data"
SDK_PKG_DIR = REPO_ROOT / "packages" / "sdk-python"

for _p in (str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zedda_data import cli  # noqa: E402


def _cli_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)])
    return env


def test_cli01_info_is_read_only_and_does_not_create_data_dir(tmp_path):
    """Verify `zedda info` never creates nonexistent data directories on disk."""
    target_dir = tmp_path / "should_not_exist"
    assert not target_dir.exists()

    res = subprocess.run(
        [sys.executable, "-m", "zedda_data.cli", "info", "--data-dir", str(target_dir)],
        cwd=str(tmp_path),
        env=_cli_env(),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr
    assert not target_dir.exists()
    assert "not initialized yet" in res.stdout


def test_cli01_non_loopback_bind_requires_auth_or_explicit_unsafe_opt_in(tmp_path):
    """Verify binding 0.0.0.0 with REQUIRE_AUTH=false without --unsafe-no-auth fails closed."""
    data_dir = tmp_path / "non_loopback"
    env = _cli_env()
    env["REQUIRE_AUTH"] = "false"

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "zedda_data.cli",
            "start",
            "--host",
            "0.0.0.0",
            "--port",
            "8999",
            "--data-dir",
            str(data_dir),
            "--no-browser",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 1
    assert "non-loopback" in (res.stderr + res.stdout).lower()
    assert not data_dir.exists()


def test_cli01_weak_secret_key_and_migration_failure_abort_startup(tmp_path, monkeypatch):
    """Verify weak SECRET_KEY env and failed Alembic migrations both prevent server startup."""
    monkeypatch.setenv("SECRET_KEY", "too-short")
    with pytest.raises(ValueError, match="weak"):
        cli.ensure_secret_key(tmp_path / "sec_dir")

    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    space_dir = tmp_path / "dir with spaces"
    cfg = cli.configure_environment(
        data_dir=space_dir,
        engine_dir=REPO_ROOT / "services" / "core-engine",
        web_dir=None,
        host="127.0.0.1",
        port=8123,
        explicit_data_dir=True,
    )
    assert cfg["mlflow_uri"].startswith("file:///")
    assert " " not in cfg["mlflow_uri"]

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated alembic corruption")

    monkeypatch.setattr(cli, "run_migrations", _boom)
    monkeypatch.setattr(cli, "is_port_available", lambda *_a, **_kw: True)
    args = cli.build_parser().parse_args(["start", "--host", "127.0.0.1", "--port", "8123", "--data-dir", str(space_dir)])
    assert cli._cmd_start(args) == 1
