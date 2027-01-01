"""
Build helper for `packages/zedda-data`.

Stages clean copies of:
  1. `services/core-engine/` -> `zedda_data/_engine/`
  2. `apps/web/out/`         -> `zedda_data/_web_dist/`
  3. `packages/sdk-python/autosage/` -> `packages/zedda-data/autosage/`

Usage:
  python packages/zedda-data/build_bundle.py
  python packages/zedda-data/build_bundle.py --build-ui
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys

PKG_ROOT = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent.parent
ENGINE_SRC = REPO_ROOT / "services" / "core-engine"
WEB_SRC = REPO_ROOT / "apps" / "web"
WEB_OUT = WEB_SRC / "out"
SDK_SRC = REPO_ROOT / "packages" / "sdk-python" / "autosage"

ENGINE_DST = PKG_ROOT / "zedda_data" / "_engine"
WEB_DST = PKG_ROOT / "zedda_data" / "_web_dist"
SDK_DST = PKG_ROOT / "autosage"

ENGINE_IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    "pytest-cache-files-*",
    ".ruff_cache",
    ".mypy_cache",
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "*.egg-info",
    "dist",
    "build",
    "tests",
    "storage_data",
    "local_storage",
    "artifacts",
    "mlruns",
    "mlartifacts",
    ".env",
    ".env.*",
    "*.db",
    "*.db-*",
    "*.sqlite*",
    "*.duckdb*",
    "*.pem",
    "*.key",
    "*.log",
)

COMMON_IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    "*.egg-info",
)


def _reset_dir(path: pathlib.Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def build_static_ui() -> None:
    env = os.environ.copy()
    env["NEXT_OUTPUT_MODE"] = "export"
    env["NEXT_PUBLIC_EMBEDDED_UI"] = "1"
    pnpm_bin = shutil.which("pnpm")
    if pnpm_bin and (WEB_SRC / "pnpm-lock.yaml").is_file():
        runner = pnpm_bin
    else:
        runner = "npm.cmd" if os.name == "nt" else "npm"
    print(f"[build_bundle] Building static Next.js UI export (`apps/web/out`) using {runner}...")
    subprocess.run([runner, "run", "build:export"], cwd=str(WEB_SRC), env=env, check=True)


def stage_bundles(build_ui: bool = False, require_ui: bool = True) -> dict[str, int]:
    if not (ENGINE_SRC / "main.py").is_file():
        raise FileNotFoundError(f"Core Engine not found at {ENGINE_SRC}")
    if not (SDK_SRC / "__init__.py").is_file():
        raise FileNotFoundError(f"SDK package not found at {SDK_SRC}")

    if build_ui:
        build_static_ui()

    _reset_dir(ENGINE_DST)
    shutil.copytree(ENGINE_SRC, ENGINE_DST, ignore=ENGINE_IGNORE)
    version_src = REPO_ROOT / "VERSION"
    if version_src.is_file():
        shutil.copy2(version_src, ENGINE_DST / "VERSION")

    _reset_dir(SDK_DST)
    shutil.copytree(SDK_SRC, SDK_DST, ignore=COMMON_IGNORE)
    if version_src.is_file():
        shutil.copy2(version_src, SDK_DST / "VERSION")

    _reset_dir(WEB_DST)
    if (WEB_OUT / "index.html").is_file():
        shutil.copytree(WEB_OUT, WEB_DST, ignore=COMMON_IGNORE)
    elif require_ui:
        raise FileNotFoundError(
            f"Static UI export missing at {WEB_OUT / 'index.html'}. "
            "Run `npm run build:export` inside apps/web or pass --build-ui."
        )

    def _stats(root: pathlib.Path) -> tuple[int, float]:
        if not root.exists():
            return 0, 0.0
        files = [p for p in root.rglob("*") if p.is_file()]
        total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
        return len(files), total_mb

    e_cnt, e_mb = _stats(ENGINE_DST)
    w_cnt, w_mb = _stats(WEB_DST)
    s_cnt, s_mb = _stats(SDK_DST)

    print(f"[build_bundle] Staged _engine   : {e_cnt} files ({e_mb:.2f} MB)")
    print(f"[build_bundle] Staged _web_dist : {w_cnt} files ({w_mb:.2f} MB)")
    print(f"[build_bundle] Staged autosage  : {s_cnt} files ({s_mb:.2f} MB)")
    return {"engine_files": e_cnt, "web_files": w_cnt, "sdk_files": s_cnt}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage runtime bundles for zedda-data wheel packaging.")
    parser.add_argument("--build-ui", action="store_true", help="Run Next.js static export before staging")
    parser.add_argument("--allow-missing-ui", action="store_true", help="Proceed even if apps/web/out does not exist")
    args = parser.parse_args(argv)
    stage_bundles(build_ui=args.build_ui, require_ui=not args.allow_missing_ui)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
