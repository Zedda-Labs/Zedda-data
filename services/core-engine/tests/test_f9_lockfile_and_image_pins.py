"""F9 regression tests: Python lock file and pinned Docker image versions."""

from __future__ import annotations

import pathlib
import re

import pytest
from packaging.requirements import Requirement

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CORE_DIR = REPO_ROOT / "services" / "core-engine"
LOCKFILE = CORE_DIR / "requirements.lock"
REQ_TXT = CORE_DIR / "requirements.txt"
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
DOCKERFILES = [
    CORE_DIR / "Dockerfile",
    REPO_ROOT / "services" / "ml-worker" / "Dockerfile",
    REPO_ROOT / "apps" / "web" / "Dockerfile",
]

UNPINNED_BASE_IMAGES = {
    "postgres:16-alpine",
    "redis:7-alpine",
    "minio/minio:latest",
    "python:3.12-slim",
    "node:20-alpine",
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_f9_requirements_lockfile_exists_and_pins_exact_versions():
    assert LOCKFILE.is_file(), f"Missing Python lock file: {LOCKFILE}"

    lines = [
        line.strip()
        for line in LOCKFILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    pip_flags = [l for l in lines if l.startswith("-")]
    pkg_lines = [l for l in lines if not l.startswith("-")]

    assert any("--extra-index-url https://download.pytorch.org/whl/cpu" in f for f in pip_flags)
    assert len(pkg_lines) >= 140, f"Expected full transitive lockfile (>=140 pkgs), got {len(pkg_lines)}"

    locked_names: set[str] = set()
    for line in pkg_lines:
        assert " @ " not in line and "file://" not in line, f"Local path leak in lockfile: {line}"
        req = Requirement(line)
        locked_names.add(_norm(req.name))
        specs = list(req.specifier)
        assert len(specs) == 1 and specs[0].operator == "==", f"Expected exact '==' pin, got: {line}"

    # Every top-level package declared in requirements.txt must be locked.
    for raw in REQ_TXT.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        req = Requirement(s)
        assert _norm(req.name) in locked_names, f"Missing top-level dependency {req.name} from requirements.lock"


def test_f9_docker_compose_and_dockerfiles_use_pinned_images_and_lockfile():
    compose_text = COMPOSE_FILE.read_text(encoding="utf-8")
    compose_images = re.findall(r"^\s*image:\s*([^\s#]+)", compose_text, flags=re.MULTILINE)
    assert len(compose_images) >= 3
    for img in compose_images:
        assert not img.endswith(":latest"), f"Unpinned ':latest' tag in docker-compose.yml: {img}"
        assert img not in UNPINNED_BASE_IMAGES, f"Unpinned floating major/minor tag in docker-compose.yml: {img}"
        # Require explicit minor/patch release version or release timestamp/digest
        assert re.search(r":(?:[0-9]+\.[0-9]+(?:\.[0-9]+)?|RELEASE\.[0-9TZ-]+)", img), (
            f"Compose image tag lacks explicit patch/release pin: {img}"
        )

    for df in DOCKERFILES:
        text = df.read_text(encoding="utf-8")
        from_images = re.findall(r"^\s*FROM\s+([^\s]+)", text, flags=re.MULTILINE)
        assert from_images, f"No FROM instruction in {df}"
        for img in from_images:
            assert not img.endswith(":latest"), f"Unpinned ':latest' in {df}: {img}"
            assert img not in UNPINNED_BASE_IMAGES, f"Unpinned floating base image in {df}: {img}"
            assert re.search(r":[0-9]+\.[0-9]+\.[0-9]+", img), f"Base image lacks exact X.Y.Z pin in {df}: {img}"

        if df.parent.name in {"core-engine", "ml-worker"}:
            assert "requirements.lock" in text, f"{df} must install from requirements.lock"
            assert ">=" not in text, f"{df} must not contain unpinned '>=' package ranges"
