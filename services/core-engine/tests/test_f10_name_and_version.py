"""F10 regression tests: unified product name ('AutoSage Data') and single VERSION source."""

from __future__ import annotations

import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CORE_DIR = REPO_ROOT / "services" / "core-engine"
TESTS_DIR = pathlib.Path(__file__).resolve().parent
ZEDDA_PKG_DIR = REPO_ROOT / "packages" / "zedda-data"
SDK_PKG_DIR = REPO_ROOT / "packages" / "sdk-python"

for p in (str(TESTS_DIR), str(CORE_DIR), str(ZEDDA_PKG_DIR), str(SDK_PKG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_f10_single_version_source_across_packages_api_and_web(monkeypatch):
    version_file = REPO_ROOT / "VERSION"
    assert version_file.is_file(), f"Missing canonical root VERSION file: {version_file}"
    expected_version = version_file.read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", expected_version), f"Invalid VERSION: {expected_version!r}"

    # Package metadata manifests must match root VERSION cleanly.
    web_pkg = json.loads((REPO_ROOT / "apps" / "web" / "package.json").read_text(encoding="utf-8"))
    assert web_pkg["version"] == expected_version

    zedda_toml = (ZEDDA_PKG_DIR / "pyproject.toml").read_text(encoding="utf-8")
    sdk_toml = (SDK_PKG_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{expected_version}"' in zedda_toml
    assert f'version = "{expected_version}"' in sdk_toml

    # Runtime Python helpers must read from VERSION dynamically without drifted versions.
    import autosage
    import config
    import main
    import zedda_data

    assert config.get_app_version() == expected_version
    assert main.app.version == expected_version
    assert zedda_data.__version__ == expected_version
    assert autosage.__version__ == expected_version

    from helpers import isolated_app_client

    with isolated_app_client(monkeypatch, prefix="autosage_f10_") as (client, *_):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["version"] == expected_version

    next_cfg = (REPO_ROOT / "apps" / "web" / "next.config.ts").read_text(encoding="utf-8")
    assert "VERSION" in next_cfg and "NEXT_PUBLIC_APP_VERSION" in next_cfg


def test_f10_product_branding_is_consistently_autosage_data():
    files_to_check = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "apps" / "web" / "src" / "app" / "layout.tsx",
        REPO_ROOT / "apps" / "web" / "src" / "components" / "workspace" / "HomeDashboard.tsx",
        REPO_ROOT / "apps" / "web" / "src" / "components" / "workspace" / "CommandCenter.tsx",
        REPO_ROOT / "apps" / "web" / "src" / "lib" / "pipelineCodegen.ts",
        ZEDDA_PKG_DIR / "zedda_data" / "cli.py",
        CORE_DIR / "routers" / "llm_ops.py",
    ]
    for path in files_to_check:
        text = path.read_text(encoding="utf-8")
        for legacy_label in ("Zedda Data", "Zedda Studio", "Zedda Cortex"):
            assert legacy_label not in text, f"Mixed legacy branding {legacy_label!r} still in {path}"

    # Verify UI and README feature the canonical AutoSage Data product name.
    assert "AutoSage Data" in (REPO_ROOT / "apps" / "web" / "src" / "components" / "workspace" / "HomeDashboard.tsx").read_text(
        encoding="utf-8"
    )
    assert "AutoSage Data" in (ZEDDA_PKG_DIR / "zedda_data" / "cli.py").read_text(encoding="utf-8")
    assert "AutoSage Data" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
