import pathlib
import re
import importlib.metadata as importlib_metadata
import yaml

from config import Settings

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CORE_DIR = REPO_ROOT / "services" / "core-engine"
WORKER_DIR = REPO_ROOT / "services" / "ml-worker"
WEB_DIR = REPO_ROOT / "apps" / "web"


def test_infra06_dockerfiles_are_multistage_nonroot_and_strip_build_tools():
    """INFRA-06: core-engine, ml-worker, and web Dockerfiles use multi-stage builds, non-root users, and minimal runtime layers."""
    for df_path in (CORE_DIR / "Dockerfile", WORKER_DIR / "Dockerfile", WEB_DIR / "Dockerfile"):
        text = df_path.read_text(encoding="utf-8")
        from_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")]
        assert len(from_lines) >= 2, f"{df_path} must use a multi-stage build"
        assert re.search(r"^\s*USER\s+(?!root\b)\S+", text, re.MULTILINE), f"{df_path} must run as non-root USER"

        # Runtime stage must not install build-essential
        final_stage = text.split(from_lines[-1], 1)[1]
        assert "build-essential" not in final_stage, f"{df_path} runtime stage must omit build-essential"


def test_infra06_pinned_requirements_match_lockfile_and_installed_env():
    """INFRA-06: Direct Python dependencies are exact-pinned and match requirements.lock + verified environment."""
    req_lines = [
        line.strip()
        for line in (CORE_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert req_lines
    assert not any(">=" in line or "<=" in line or "~=" in line for line in req_lines), (
        f"Unpinned dependency operator found in requirements.txt: {req_lines}"
    )

    lock_lines = [
        line.strip()
        for line in (CORE_DIR / "requirements.lock").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#") and not line.strip().startswith("-")
    ]
    assert not any("-e " in line or "+cpu" in line or "pywin32" in line for line in lock_lines)

    lock_map: dict[str, str] = {}
    for line in lock_lines:
        name, ver = line.split("==", 1)
        lock_map[name.lower().replace("_", "-")] = ver

    for line in req_lines:
        pkg_raw, ver = line.split("==", 1)
        pkg_name = pkg_raw.split("[", 1)[0].lower().replace("_", "-")
        assert pkg_name in lock_map, f"{pkg_name} missing from requirements.lock"
        assert lock_map[pkg_name] == ver, f"Lockfile mismatch for {pkg_name}: {lock_map[pkg_name]} != {ver}"
        installed = importlib_metadata.version(pkg_name).split("+", 1)[0]
        assert installed == ver, f"Installed env mismatch for {pkg_name}: {installed} != {ver}"

    worker_req = (WORKER_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "-r ../core-engine/requirements.txt" in worker_req


def test_infra06_compose_and_cors_configuration():
    """INFRA-06: CORS_ORIGINS is parameterized cleanly across Compose, .env.example, and Settings."""
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    ce_env = "\n".join(compose["services"]["core-engine"]["environment"])
    assert "CORS_ORIGINS=${CORS_ORIGINS:-" in ce_env
    assert "S3_STRICT_MODE=${S3_STRICT_MODE:-true}" in ce_env

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "CORS_ORIGINS=" in env_example
    assert "S3_STRICT_MODE=true" in env_example

    s = Settings(CORS_ORIGINS="https://app.zedda.ai, https://studio.zedda.ai")
    assert s.cors_origins_list == ["https://app.zedda.ai", "https://studio.zedda.ai"]
