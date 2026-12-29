import pathlib
import re
import socket
import subprocess
import sys
import time

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ZEDDA_PKG_DIR = REPO_ROOT / "packages" / "zedda-data"
SDK_PKG_DIR = REPO_ROOT / "packages" / "sdk-python"

for _p in (str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from helpers import isolated_app_client  # noqa: E402
from zedda_data import UnifiedClient, __version__, cli, pipeline, step  # noqa: E402


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_pd_") as env:
        yield env


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_zedda_sdk_reexports_and_cli_helpers(tmp_path, monkeypatch):
    """Verify `zedda_data` re-exports SDK primitives cleanly and CLI helpers manage state safely."""
    assert __version__ == "0.5.0"
    assert UnifiedClient is not None
    assert callable(pipeline)
    assert callable(step)

    monkeypatch.delenv("ZEDDA_DATA_DIR", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)

    data_dir = cli.resolve_data_dir(str(tmp_path / "custom_zedda"))
    assert data_dir.is_dir()
    assert (data_dir / "storage").is_dir()
    assert (data_dir / "mlruns").is_dir()

    key1 = cli.ensure_secret_key(data_dir)
    key2 = cli.ensure_secret_key(data_dir)
    assert len(key1) >= 32
    assert key1 == key2
    assert (data_dir / ".secret_key").read_text(encoding="utf-8").strip() == key1

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupant:
        occupant.bind(("127.0.0.1", 0))
        occupant.listen(1)
        busy_port = occupant.getsockname()[1]
        assert cli.is_port_available("127.0.0.1", busy_port) is False

    free_port = _find_free_port()
    assert cli.is_port_available("127.0.0.1", free_port) is True


def test_static_ui_mount_spa_routing_and_api_404(tmp_path):
    """Verify `mount_static_ui` serves Next export assets + SPA fallback while keeping /api/* JSON 404."""
    import main as main_mod

    ui_dir = tmp_path / "out"
    next_static = ui_dir / "_next" / "static" / "chunks"
    next_static.mkdir(parents=True)
    (ui_dir / "index.html").write_text(
        "<!doctype html><html><body>Zedda Studio Index</body></html>",
        encoding="utf-8",
    )
    (ui_dir / "studio.html").write_text(
        "<!doctype html><html><body>Zedda Studio Route</body></html>",
        encoding="utf-8",
    )
    (next_static / "app.js").write_text("console.log('zedda-ui');", encoding="utf-8")

    mini_app = FastAPI()

    @mini_app.get("/api/v1/ping")
    async def _ping():
        return {"pong": True}

    assert main_mod.mount_static_ui(mini_app, ui_dir) is True

    with TestClient(mini_app) as tc:
        r_idx = tc.get("/")
        assert r_idx.status_code == 200
        assert "Zedda Studio Index" in r_idx.text

        r_js = tc.get("/_next/static/chunks/app.js")
        assert r_js.status_code == 200
        assert "zedda-ui" in r_js.text

        r_sub = tc.get("/studio")
        assert r_sub.status_code == 200
        assert "Zedda Studio Route" in r_sub.text

        r_spa = tc.get("/workspace/models/alpha")
        assert r_spa.status_code == 200
        assert "Zedda Studio Index" in r_spa.text

        r_api_ok = tc.get("/api/v1/ping")
        assert r_api_ok.status_code == 200
        assert r_api_ok.json() == {"pong": True}

        r_api_missing = tc.get("/api/v1/nonexistent-endpoint")
        assert r_api_missing.status_code == 404
        assert r_api_missing.json() == {"detail": "Not found"}


def test_studio_chat_endpoint_fallback_and_gateway_flow(isolated_env, monkeypatch):
    """Verify POST /api/v1/llm/studio-chat falls back cleanly (503) and logs cost when active."""
    client, _, _, _ = isolated_env

    from config import settings
    from routers import llm_ops
    from services import llm_gateway_service

    for key_attr in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setattr(settings, key_attr, "")

    # Without external provider keys configured, endpoint returns clean HTTP 503 (never 500)
    r_unconf = client.post(
        "/api/v1/llm/studio-chat",
        json={
            "question": "Which model won?",
            "context": {
                "activeStage": "train",
                "dataset": {"filename": "churn.csv", "rows": 500, "columns": 8, "schema": []},
            },
            "history": [],
        },
    )
    assert r_unconf.status_code == 503

    async def _fake_creds(db, org_id, provider):
        if provider == "openai":
            return ("sk-test-key-1234", None)
        return (None, None)

    monkeypatch.setattr(llm_ops, "_resolve_provider_credentials", _fake_creds)

    # Upstream failure (e.g. invalid API key / network outage) gracefully returns 503 instead of crashing 500
    async def _failing_invoke(provider, model, messages, **kwargs):
        raise RuntimeError("Upstream 401 Unauthorized")

    monkeypatch.setattr(llm_gateway_service, "invoke_llm_provider", _failing_invoke)
    r_err = client.post(
        "/api/v1/llm/studio-chat",
        json={"question": "Which model won?", "context": {}, "history": []},
    )
    assert r_err.status_code == 503

    # With working provider gateway, sanitizes PII, responds, and records LLMRequestLog
    captured = {}

    async def _fake_invoke(provider, model, messages, **kwargs):
        captured["provider"] = provider
        captured["model"] = model
        captured["messages"] = messages
        return {
            "choices": [{"message": {"content": "LightGBM achieved the highest ROC AUC on churn.csv."}}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 14, "total_tokens": 56},
            "latency_ms": 18.5,
        }

    monkeypatch.setattr(llm_ops, "_resolve_provider_credentials", _fake_creds)
    monkeypatch.setattr(llm_gateway_service, "invoke_llm_provider", _fake_invoke)

    r_ok = client.post(
        "/api/v1/llm/studio-chat",
        json={
            "question": "Email results to alice@example.com — which model won?",
            "context": {
                "activeStage": "train",
                "trainingRun": {
                    "problemType": "classification",
                    "targetColumn": "churn",
                    "models": [{"name": "LightGBM", "isBest": True}],
                },
            },
            "history": [{"role": "user", "content": "Hello"}],
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert body["success"] is True
    assert body["source"] == "llm_gateway"
    assert "LightGBM" in body["response"]

    # PII redaction happened before outbound LLM call
    last_msg = captured["messages"][-1]["content"]
    assert "alice@example.com" not in last_msg
    assert "[REDACTED" in last_msg

    # FinOps usage telemetry logged under `studio-cortex`
    r_usage = client.get("/api/v1/llm/usage")
    assert r_usage.status_code == 200
    tags = {row["project_tag"]: row for row in r_usage.json().get("by_tag", [])}
    assert "studio-cortex" in tags
    assert tags["studio-cortex"]["tokens"] >= 56


def test_zedda_info_and_port_collision_exit(tmp_path):
    """Verify `zedda info` output and graceful non-zero exit when port is already bound."""
    import os

    full_env = os.environ.copy()
    full_env["PYTHONPATH"] = os.pathsep.join([str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)])

    data_dir = tmp_path / "info_home"
    r_info = subprocess.run(
        [sys.executable, "-m", "zedda_data.cli", "info", "--data-dir", str(data_dir)],
        cwd=str(tmp_path),
        env=full_env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_info.returncode == 0, r_info.stderr
    assert "zedda-data version : 0.5.0" in r_info.stdout
    assert str(data_dir.resolve()) in r_info.stdout

    # Port collision test
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupant:
        occupant.bind(("127.0.0.1", 0))
        occupant.listen(1)
        busy_port = occupant.getsockname()[1]

        r_busy = subprocess.run(
            [
                sys.executable,
                "-m",
                "zedda_data.cli",
                "start",
                "--host",
                "127.0.0.1",
                "--port",
                str(busy_port),
                "--data-dir",
                str(tmp_path / "busy_home"),
                "--no-browser",
            ],
            cwd=str(tmp_path),
            env=full_env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert r_busy.returncode == 1
        assert "already in use" in (r_busy.stderr + r_busy.stdout)


def test_zedda_start_cli_subprocess_boot_ui_and_api_smoke(tmp_path):
    """
    Launch `zedda start` from an empty temp directory with zero Docker/Postgres/Node:
      - Boots `/health` HTTP 200 in < 15s
      - Auto-creates `~/.zedda` style SQLite + Alembic tables + `.secret_key`
      - Serves static Studio HTML + `/_next/static/*` JS/CSS chunks + JSON 404 for unknown `/api/*`
      - Executes dataset upload + DuckDB federation SQL query end-to-end
    """
    import os

    port = _find_free_port()
    data_dir = tmp_path / "zedda_runtime"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)])
    env["ZEDDA_NO_BROWSER"] = "1"
    for var in ("DATABASE_URL", "S3_ENDPOINT_URL", "REDIS_URL", "STATIC_UI_DIR"):
        env.pop(var, None)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "zedda_data.cli",
            "start",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--data-dir",
            str(data_dir),
            "--no-browser",
            "--log-level",
            "warning",
        ],
        cwd=str(tmp_path),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    base_url = f"http://127.0.0.1:{port}"
    boot_elapsed = None
    try:
        with httpx.Client(timeout=2.0) as hc:
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=5)
                    raise AssertionError(f"zedda start exited early ({proc.returncode}):\nSTDOUT:{out}\nSTDERR:{err}")
                try:
                    r = hc.get(f"{base_url}/health")
                    if r.status_code == 200:
                        boot_elapsed = time.perf_counter() - t0
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.15)

            assert boot_elapsed is not None, "Server did not become healthy within 30s"
            assert boot_elapsed < 25.0, f"CLI boot exceeded 25s cold-boot SLA: {boot_elapsed:.2f}s"

            health = hc.get(f"{base_url}/health").json()
            assert health["status"] == "ok"
            assert health["environment"] == "local"
            assert health["worker_mode"] == "inline"

            assert (data_dir / "zedda.db").is_file()
            assert (data_dir / ".secret_key").is_file()

            # Verify embedded Web UI if staged/built
            if cli.resolve_web_dir() is not None:
                r_ui = hc.get(f"{base_url}/")
                assert r_ui.status_code == 200
                assert "text/html" in r_ui.headers.get("content-type", "")
                assert "Zedda" in r_ui.text or "AutoSage" in r_ui.text
                match = re.search(r'(/_next/static/[^"\'\s>]+?\.(?:js|css))', r_ui.text)
                assert match is not None, "Expected Next.js /_next/static asset link in HTML"
                r_asset = hc.get(f"{base_url}{match.group(1)}")
                assert r_asset.status_code == 200

            # Unknown /api/* still returns JSON 404 (not SPA index.html)
            r_404 = hc.get(f"{base_url}/api/v1/does-not-exist")
            assert r_404.status_code == 404
            expected_404 = "Not found" if cli.resolve_web_dir() is not None else "Not Found"
            assert r_404.json()["detail"] == expected_404

            # End-to-end API smoke inside CLI process: project + CSV upload + DuckDB federation SQL
            r_proj = hc.post(f"{base_url}/api/v1/projects", json={"name": "CLI Local Project"}, timeout=15.0)
            assert r_proj.status_code in (200, 201), r_proj.text
            pid = r_proj.json()["id"]

            csv_bytes = b"customer_id,spend,churn\n1,120.5,0\n2,340.0,1\n3,89.0,0\n"
            r_up = hc.post(
                f"{base_url}/api/v1/datasets/upload",
                files={"file": ("cli_customers.csv", csv_bytes, "text/csv")},
                data={"project_id": pid, "name": "cli_customers"},
                timeout=15.0,
            )
            assert r_up.status_code in (200, 201), r_up.text
            ds_id = r_up.json()["id"]

            r_prof = hc.post(f"{base_url}/api/v1/datasets/{ds_id}/profile", timeout=15.0)
            assert r_prof.status_code == 200, r_prof.text
            convs = [
                {
                    "column": s["column"],
                    "target_type": s["suggestedType"],
                    "date_format": s.get("suggestedFormat"),
                }
                for s in (r_prof.json().get("suggestedTypeConversions") or [])
                if not s.get("ambiguousDateOrder") and int(s.get("invalidCount") or 0) == 0
            ]
            if convs:
                r_app = hc.post(
                    f"{base_url}/api/v1/datasets/{ds_id}/approve-types",
                    json={"conversions": convs},
                    timeout=15.0,
                )
                assert r_app.status_code == 200, r_app.text
                ds_id = r_app.json()["dataset_id"]

            r_fed = hc.post(
                f"{base_url}/api/v1/federation/query",
                json={
                    "project_id": pid,
                    "nodes": [{"source_type": "dataset", "dataset_id": ds_id, "alias": "cust"}],
                    "edges": [],
                    "computed_columns": [{"name": "double_spend", "expression": "cust.spend * 2"}],
                    "dry_run": True,
                    "preview_limit": 20,
                },
                timeout=20.0,
            )
            assert r_fed.status_code == 200, r_fed.text
            fed = r_fed.json()
            assert fed["row_count"] == 3
            assert fed["rows"][0]["double_spend"] == pytest.approx(241.0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_build_bundle_excludes_venv_and_runtime_artifacts(tmp_path):
    """Verify build_bundle ignore patterns exclude .venv, node_modules, secrets, DBs, and tests."""
    import importlib.util
    import pathlib
    import shutil

    repo_root = pathlib.Path(__file__).resolve().parents[3]
    bundle_script = repo_root / "packages" / "zedda-data" / "build_bundle.py"
    spec = importlib.util.spec_from_file_location("zedda_build_bundle_test", bundle_script)
    assert spec is not None and spec.loader is not None
    build_bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_bundle)

    mock_engine = tmp_path / "engine_src"
    (mock_engine / "routers").mkdir(parents=True)
    (mock_engine / "routers" / "__init__.py").write_text("", encoding="utf-8")
    (mock_engine / "main.py").write_text("# engine entry\n", encoding="utf-8")

    # Artifacts that must never be bundled into wheel/sdist
    (mock_engine / ".venv" / "Scripts").mkdir(parents=True)
    (mock_engine / ".venv" / "Scripts" / "python.exe").write_text("bin", encoding="utf-8")
    (mock_engine / "venv" / "lib").mkdir(parents=True)
    (mock_engine / "venv" / "lib" / "site.py").write_text("", encoding="utf-8")
    (mock_engine / "node_modules" / "pkg").mkdir(parents=True)
    (mock_engine / "node_modules" / "pkg" / "index.js").write_text("", encoding="utf-8")
    (mock_engine / "tests").mkdir()
    (mock_engine / "tests" / "test_secret.py").write_text("", encoding="utf-8")
    (mock_engine / "storage_data").mkdir()
    (mock_engine / "storage_data" / "payload.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (mock_engine / ".env").write_text("JWT_SECRET_KEY=topsecret\n", encoding="utf-8")
    (mock_engine / ".env.local").write_text("OPENAI_API_KEY=sk-123\n", encoding="utf-8")
    (mock_engine / "autosage.db").write_text("sqlite", encoding="utf-8")
    (mock_engine / "cache.duckdb").write_text("duckdb", encoding="utf-8")
    (mock_engine / "debug.log").write_text("log line\n", encoding="utf-8")

    staged = tmp_path / "engine_dst"
    shutil.copytree(mock_engine, staged, ignore=build_bundle.ENGINE_IGNORE)

    assert (staged / "main.py").is_file()
    assert (staged / "routers" / "__init__.py").is_file()
    for forbidden in (
        ".venv",
        "venv",
        "node_modules",
        "tests",
        "storage_data",
        ".env",
        ".env.local",
        "autosage.db",
        "cache.duckdb",
        "debug.log",
    ):
        assert not (staged / forbidden).exists(), f"Excluded artifact leaked into bundle: {forbidden}"


def test_run_migrations_skips_and_escapes_percent_url(tmp_path, monkeypatch):
    """Verify ZEDDA_SKIP_MIGRATIONS bypasses Alembic and percent signs in DB URLs do not fail ConfigParser."""
    from zedda_data import cli

    engine_dir = tmp_path / "engine"
    (engine_dir / "alembic").mkdir(parents=True)
    (engine_dir / "alembic.ini").write_text("[alembic]\nscript_location = alembic\n", encoding="utf-8")

    calls = []
    monkeypatch.setattr(
        "alembic.command.upgrade",
        lambda cfg, rev: calls.append((cfg.get_main_option("sqlalchemy.url"), rev)),
    )

    monkeypatch.setenv("ZEDDA_SKIP_MIGRATIONS", "1")
    cli.run_migrations(engine_dir, "postgresql://user:p%40ss@localhost:5432/zedda")
    assert calls == []

    monkeypatch.delenv("ZEDDA_SKIP_MIGRATIONS", raising=False)
    encoded_url = "postgresql://user:p%40ss@localhost:5432/zedda%20db"
    cli.run_migrations(engine_dir, encoded_url)
    assert calls == [(encoded_url, "head")]
