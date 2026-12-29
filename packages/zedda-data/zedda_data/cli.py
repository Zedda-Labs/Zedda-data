"""
zedda CLI — Boot AutoSage Data Studio + Core Engine + SQLite + DuckDB in one command.
"""

from __future__ import annotations

import argparse
import importlib.util
import ipaddress
import os
import pathlib
import secrets
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Optional

from zedda_data import __version__


def _pkg_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def _resolve_repo_root() -> Optional[pathlib.Path]:
    """Locate the monorepo root when running in editable source checkout."""
    for parent in _pkg_dir().parents:
        if (parent / "services" / "core-engine" / "main.py").is_file():
            return parent
    return None


def resolve_engine_dir() -> pathlib.Path:
    """Resolve the Core Engine Python directory (bundled `_engine` or monorepo dev)."""
    bundled = _pkg_dir() / "_engine"
    if (bundled / "main.py").is_file():
        return bundled

    repo_root = _resolve_repo_root()
    if repo_root:
        dev_engine = repo_root / "services" / "core-engine"
        if (dev_engine / "main.py").is_file():
            return dev_engine

    raise RuntimeError(
        "Core Engine bundle not found. Run `python packages/zedda-data/build_bundle.py` "
        "or reinstall `zedda-data`."
    )


def resolve_web_dir() -> Optional[pathlib.Path]:
    """Resolve the static Next.js export directory if available."""
    env_override = (os.environ.get("ZEDDA_STATIC_UI_DIR") or "").strip()
    if env_override:
        p = pathlib.Path(env_override).resolve()
        if (p / "index.html").is_file():
            return p

    bundled = _pkg_dir() / "_web_dist"
    if (bundled / "index.html").is_file():
        return bundled

    repo_root = _resolve_repo_root()
    if repo_root:
        dev_out = repo_root / "apps" / "web" / "out"
        if (dev_out / "index.html").is_file():
            return dev_out

    return None


def resolve_data_dir(cli_data_dir: Optional[str] = None, *, create: bool = True) -> pathlib.Path:
    """Resolve `~/.zedda` or custom `--data-dir` / `ZEDDA_DATA_DIR`."""
    raw = (cli_data_dir or os.environ.get("ZEDDA_DATA_DIR") or "").strip()
    data_dir = pathlib.Path(raw).expanduser().resolve() if raw else (pathlib.Path.home() / ".zedda").resolve()
    if create:
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "storage").mkdir(parents=True, exist_ok=True)
        (data_dir / "mlruns").mkdir(parents=True, exist_ok=True)
    return data_dir


_WEAK_SECRET_VALUES = frozenset(
    {
        "change-this-in-production-use-strong-random-key",
        "change-me-to-a-long-random-secret-key",
        "autosage-production-secret-key-change-me",
        "dev-secret-key",
        "secret",
        "password",
        "autosage-secret",
    }
)


def _is_loopback_host(host: str) -> bool:
    cleaned = (host or "").strip().strip("[]").lower()
    if cleaned in {"127.0.0.1", "localhost", "::1"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


is_local_host = _is_loopback_host


def ensure_secret_key(data_dir: pathlib.Path) -> str:
    """Return stable Fernet/JWT secret key persisted inside `data_dir/.secret_key`."""
    existing = (os.environ.get("SECRET_KEY") or "").strip()
    if existing:
        if existing.lower() in _WEAK_SECRET_VALUES or len(existing) < 32:
            raise ValueError(
                "Configured SECRET_KEY is too weak: must be at least 32 characters and not a default placeholder."
            )
        return existing

    data_dir.mkdir(parents=True, exist_ok=True)
    key_file = data_dir / ".secret_key"
    if key_file.is_file():
        stored = key_file.read_text(encoding="utf-8").strip()
        if len(stored) >= 32 and stored.lower() not in _WEAK_SECRET_VALUES:
            return stored

    generated = secrets.token_urlsafe(48)
    key_file.write_text(generated, encoding="utf-8")
    try:
        if os.name != "nt":
            os.chmod(key_file, 0o600)
    except OSError:
        pass
    return generated


def is_port_available(host: str, port: int) -> bool:
    """Verify whether `host:port` is free before starting Uvicorn."""
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    if host == "::":
        check_host = "::1"
    family = socket.AF_INET6 if ":" in check_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        try:
            probe.bind((check_host, port))
            return True
        except OSError:
            return False


def configure_environment(
    data_dir: pathlib.Path,
    engine_dir: pathlib.Path,
    web_dir: Optional[pathlib.Path],
    host: str,
    port: int,
    explicit_data_dir: bool = False,
) -> dict[str, str]:
    """Configure environment variables for zero-external-infra local mode."""
    secret_key = ensure_secret_key(data_dir)
    db_file = data_dir / "zedda.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    storage_dir = data_dir / "storage"
    mlruns_dir = data_dir / "mlruns"

    os.environ["HOST"] = host
    os.environ["PORT"] = str(port)
    os.environ["ZEDDA_DATA_DIR"] = str(data_dir)
    os.environ["ENV"] = os.environ.get("ENV") or "local"

    if not is_local_host(host):
        raw_req_auth = (os.environ.get("REQUIRE_AUTH") or "").strip().lower()
        if raw_req_auth in {"0", "false", "no", "off"}:
            raise RuntimeError(
                f"Refusing to bind non-local host '{host}' with REQUIRE_AUTH=false. "
                "Use --host 127.0.0.1 for local unauthenticated access or enable REQUIRE_AUTH=true."
            )
        os.environ["REQUIRE_AUTH"] = "true"
        print(
            f"[zedda] Network bind '{host}' detected — authentication enforcement (REQUIRE_AUTH=true) enabled.",
            flush=True,
        )
    if explicit_data_dir or not os.environ.get("DATABASE_URL"):
        os.environ["DATABASE_URL"] = db_url
    if explicit_data_dir or not os.environ.get("LOCAL_STORAGE_DIR"):
        os.environ["LOCAL_STORAGE_DIR"] = str(storage_dir)

    # Local standalone defaults (disable unreachable external services cleanly)
    os.environ.setdefault("S3_ENDPOINT_URL", "")
    os.environ.setdefault("REDIS_URL", "")
    os.environ.setdefault("WORKER_MODE", "inline")
    os.environ["SECRET_KEY"] = secret_key
    os.environ["STATIC_UI_DIR"] = str(web_dir) if web_dir else ""
    os.environ.setdefault("MLFLOW_TRACKING_URI", mlruns_dir.resolve().as_uri())

    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    os.environ.setdefault(
        "CORS_ORIGINS",
        ",".join(
            [
                f"http://{display_host}:{port}",
                f"http://localhost:{port}",
                f"http://127.0.0.1:{port}",
                "http://localhost:3000",
            ]
        ),
    )

    engine_str = str(engine_dir)
    if engine_str not in sys.path:
        sys.path.insert(0, engine_str)

    # Ensure child reload workers can also import Core Engine modules
    existing_pypath = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing_pypath.split(os.pathsep) if p]
    if engine_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([engine_str, *parts])

    return {
        "database_url": os.environ["DATABASE_URL"],
        "storage_dir": os.environ["LOCAL_STORAGE_DIR"],
        "static_ui_dir": os.environ["STATIC_UI_DIR"],
        "mlflow_uri": os.environ["MLFLOW_TRACKING_URI"],
    }


def run_migrations(engine_dir: pathlib.Path, db_url: str) -> None:
    """Run Alembic migrations programmatically to `head` before serving traffic."""
    if os.environ.get("ZEDDA_SKIP_MIGRATIONS", "").strip().lower() in {"1", "true", "yes"}:
        return

    alembic_ini = engine_dir / "alembic.ini"
    alembic_dir = engine_dir / "alembic"
    if not alembic_ini.is_file() or not alembic_dir.is_dir():
        raise FileNotFoundError(
            f"Alembic configuration not found under '{engine_dir}' (expected alembic.ini and alembic/)"
        )

    from alembic import command
    from alembic.config import Config

    cfg = Config(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_dir))
    # Escape '%' for ConfigParser interpolation safety with percent-encoded DB credentials.
    cfg.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    command.upgrade(cfg, "head")


def _wait_and_open_browser(
    url: str,
    health_url: str,
    started_at: float,
    open_browser: bool,
    stop_event: threading.Event,
) -> None:
    deadline = time.monotonic() + 45.0
    while not stop_event.is_set() and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    elapsed = time.perf_counter() - started_at
                    print(f"[zedda] Ready in {elapsed:.2f}s -> {url}", flush=True)
                    if open_browser:
                        webbrowser.open(url)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        stop_event.wait(0.2)


def _cmd_start(args: argparse.Namespace) -> int:
    started_at = time.perf_counter()

    if not _is_loopback_host(args.host):
        raw_req_auth = os.environ.get("REQUIRE_AUTH", "").strip().lower()
        if getattr(args, "require_auth", False):
            os.environ["REQUIRE_AUTH"] = "true"
            raw_req_auth = "true"
        if raw_req_auth in {"0", "false", "no", "off"} and not getattr(args, "unsafe_no_auth", False):
            print(
                f"[zedda] Error: Refusing to bind unauthenticated server to non-loopback host '{args.host}' with REQUIRE_AUTH=false.\n"
                "        Use --host 127.0.0.1 for local mode, unset/enable REQUIRE_AUTH=true (--require-auth),\n"
                "        or pass --unsafe-no-auth to explicitly acknowledge unauthenticated network exposure.",
                file=sys.stderr,
            )
            return 1
        if getattr(args, "unsafe_no_auth", False) and raw_req_auth in {"0", "false", "no", "off"}:
            print(
                f"[zedda] Security Warning: Exposing unauthenticated AutoSage Data Studio on non-loopback host '{args.host}'.",
                file=sys.stderr,
            )
    elif getattr(args, "require_auth", False):
        os.environ["REQUIRE_AUTH"] = "true"

    data_dir = resolve_data_dir(args.data_dir)
    engine_dir = resolve_engine_dir()
    web_dir = resolve_web_dir()

    if not is_port_available(args.host, args.port):
        print(
            f"[zedda] Error: Port {args.port} is already in use on {args.host}.\n"
            f"        Try: zedda start --port {args.port + 1}",
            file=sys.stderr,
        )
        return 1

    try:
        cfg_info = configure_environment(
            data_dir=data_dir,
            engine_dir=engine_dir,
            web_dir=web_dir,
            host=args.host,
            port=args.port,
            explicit_data_dir=bool(args.data_dir),
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[zedda] Error: Invalid security configuration: {exc}", file=sys.stderr)
        return 1

    try:
        run_migrations(engine_dir, cfg_info["database_url"])
    except Exception as exc:
        print(f"[zedda] Error: Database migration failed: {exc}", file=sys.stderr)
        return 1

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{display_host}:{args.port}"
    health_url = f"http://127.0.0.1:{args.port}/health"

    ui_status = f"Embedded Studio ({web_dir})" if web_dir else "API-only (no _web_dist bundle found)"
    print(
        "\n"
        f"  AutoSage Data v{__version__}\n"
        f"  Data Dir : {data_dir}\n"
        f"  Database : {cfg_info['database_url']}\n"
        f"  Web UI   : {ui_status}\n"
        f"  URL      : {url}\n"
        f"  API Docs : {url}/docs\n",
        flush=True,
    )

    open_browser = args.open_browser and os.environ.get("ZEDDA_NO_BROWSER") != "1"
    stop_event = threading.Event()
    watcher = threading.Thread(
        target=_wait_and_open_browser,
        args=(url, health_url, started_at, open_browser, stop_event),
        daemon=True,
    )
    watcher.start()

    try:
        import uvicorn

        uvicorn.run(
            "main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level=args.log_level,
            app_dir=str(engine_dir),
        )
    finally:
        stop_event.set()
    return 0


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _cmd_info(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir, create=False)
    engine_dir = resolve_engine_dir()
    web_dir = resolve_web_dir()
    db_path = data_dir / "zedda.db"

    extras = {
        "dl (torch/optuna/shap/mlflow)": all(_module_available(m) for m in ("torch", "torchvision", "optuna")),
        "connectors (psycopg2/pymysql/pymongo)": any(_module_available(m) for m in ("psycopg2", "pymysql", "pymongo")),
    }

    print(f"zedda-data version : {__version__}")
    print(f"Data directory     : {data_dir}")
    print(f"SQLite database    : {db_path} ({'exists' if db_path.exists() else 'not initialized yet'})")
    print(f"Engine bundle      : {engine_dir}")
    print(f"Static UI bundle   : {web_dir if web_dir else 'not found (build apps/web with NEXT_OUTPUT_MODE=export)'}")
    for label, available in extras.items():
        print(f"Optional [{label}] : {'installed' if available else 'not installed'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zedda",
        description="AutoSage Data CLI (zedda) — Local MLOps Studio, Federation Engine & Feature Store",
    )
    parser.add_argument("-V", "--version", action="store_true", help="Show version and exit")
    sub = parser.add_subparsers(dest="command")

    start_p = sub.add_parser("start", help="Boot Studio UI + Core Engine API on localhost")
    start_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    start_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    start_p.add_argument("--data-dir", default=None, help="Data directory for SQLite and storage (default: ~/.zedda)")
    start_p.add_argument(
        "--no-browser",
        action="store_false",
        dest="open_browser",
        default=True,
        help="Do not open the web browser automatically",
    )
    start_p.add_argument("--open", action="store_true", dest="open_browser", help="Open web browser when ready")
    start_p.add_argument(
        "--require-auth",
        action="store_true",
        default=False,
        help="Enforce user authentication (sets REQUIRE_AUTH=true)",
    )
    start_p.add_argument(
        "--unsafe-no-auth",
        action="store_true",
        default=False,
        help="Explicitly allow unauthenticated binding on non-loopback hosts (unsafe)",
    )
    start_p.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload (development)")
    start_p.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])

    info_p = sub.add_parser("info", aliases=["status"], help="Show environment, paths, and installed optional extras")
    info_p.add_argument("--data-dir", default=None, help="Inspect specific data directory")

    sub.add_parser("version", help="Print zedda-data version")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version or args.command == "version":
        print(f"zedda-data {__version__}")
        return 0
    if args.command == "start":
        return _cmd_start(args)
    if args.command in ("info", "status"):
        return _cmd_info(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
