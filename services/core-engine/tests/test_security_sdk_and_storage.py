import os
import pathlib
import pytest

from config import settings
from helpers import isolated_app_client
import storage as s3


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec01_03_") as env:
        yield env


def test_sdk_runs_require_auth_and_enforce_project_tenant_isolation(isolated_env, monkeypatch):
    """SEC-01: Anonymous, cross-tenant, viewer, and retired-key SDK requests fail; owners & active project keys succeed."""
    client, _, _, _ = isolated_env

    # Org A admin + viewer, Org B admin
    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "owner-a@example.com", "password": "Password123!", "org_name": "Org A"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}

    inv = client.post(
        "/api/v1/auth/orgs/invite",
        headers=hdr_a,
        json={"email": "viewer-a@example.com", "role": "viewer"},
    ).json()
    client.post(
        "/api/v1/auth/orgs/invitations/accept",
        json={"token": inv["invite_token"], "password": "Password123!"},
    )
    viewer_tok = client.post(
        "/api/v1/auth/login",
        json={"email": "viewer-a@example.com", "password": "Password123!"},
    ).json()["access_token"]
    hdr_viewer = {"Authorization": f"Bearer {viewer_tok}"}

    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "owner-b@example.com", "password": "Password123!", "org_name": "Org B"},
    ).json()
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}

    proj_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "Org A SDK Proj"}).json()
    pid_a = proj_a["id"]
    proj_b = client.post("/api/v1/projects", headers=hdr_b, json={"name": "Org B SDK Proj"}).json()
    pid_b = proj_b["id"]

    # Local unowned project (REQUIRE_AUTH=False)
    local_proj = client.post("/api/v1/projects", json={"name": "Local Unowned Proj"}).json()
    pid_local = local_proj["id"]

    # 1. Anonymous SDK requests MUST fail even when REQUIRE_AUTH=False
    assert settings.REQUIRE_AUTH is False
    anon_create = client.post(
        "/api/v1/sdk/runs",
        json={"project_id": pid_a, "name": "evil-run", "problem_type": "classification"},
    )
    assert anon_create.status_code == 401

    anon_local = client.post(
        "/api/v1/sdk/runs",
        json={"project_id": pid_local, "name": "anon-local-run", "problem_type": "classification"},
    )
    assert anon_local.status_code == 401

    # 2. Authorized owner in Org A creates run
    ok_create = client.post(
        "/api/v1/sdk/runs",
        headers=hdr_a,
        json={"project_id": pid_a, "name": "legit-run", "problem_type": "classification"},
    )
    assert ok_create.status_code == 200, ok_create.text
    run_id = ok_create.json()["run_id"]

    # 3. Cross-tenant (Org B), anonymous, and read-only viewer CANNOT patch or upload artifacts
    assert client.patch(f"/api/v1/sdk/runs/{run_id}", json={"metrics": {"accuracy": 0.99}}).status_code == 401
    assert client.patch(f"/api/v1/sdk/runs/{run_id}", headers=hdr_b, json={"metrics": {"accuracy": 0.99}}).status_code == 403
    assert client.patch(f"/api/v1/sdk/runs/{run_id}", headers=hdr_viewer, json={"metrics": {"accuracy": 0.99}}).status_code == 403

    assert client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        data={"artifact_format": "json"},
        files={"file": ("m.json", b'{"w": [1, 2]}', "application/json")},
    ).status_code == 401
    assert client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        headers=hdr_b,
        data={"artifact_format": "json"},
        files={"file": ("m.json", b'{"w": [1, 2]}', "application/json")},
    ).status_code == 403
    assert client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        headers=hdr_viewer,
        data={"artifact_format": "json"},
        files={"file": ("m.json", b'{"w": [1, 2]}', "application/json")},
    ).status_code == 403

    # Cross-tenant cannot create runs in Org A
    assert client.post(
        "/api/v1/sdk/runs",
        headers=hdr_b,
        json={"project_id": pid_a, "name": "cross-tenant", "problem_type": "classification"},
    ).status_code == 403

    # 4. Authorized owner updates run & uploads safe artifact; filename traversal is ignored
    up_ok = client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        headers=hdr_a,
        data={"artifact_format": "json"},
        files={"file": ("../../evil_name.json", b'{"weights": [0.1, 0.2]}', "application/json")},
    )
    assert up_ok.status_code == 200, up_ok.text
    storage_key = up_ok.json()["storage_key"]
    assert "evil_name" not in storage_key
    assert ".." not in storage_key
    assert storage_key.endswith(".json")

    patch_ok = client.patch(
        f"/api/v1/sdk/runs/{run_id}",
        headers=hdr_a,
        json={"status": "completed", "metrics": {"accuracy": 0.92}},
    )
    assert patch_ok.status_code == 200, patch_ok.text

    # 5. Scoped active deployment key (sec_live_...) works only for its own active project
    from models.orm_models import Deployment
    import asyncio
    _, _, session_factory, _ = isolated_env

    async def _seed_deployments():
        async with session_factory() as db:
            dep_a = Deployment(
                id="dep-a-active",
                project_id=pid_a,
                model_artifact_id=ok_create.json()["artifact_id"],
                version="v1",
                stage="staging",
                status="active",
                api_key="sec_live_active_proj_a_key",
                endpoint_path="/api/v1/predict/dep-a-active",
            )
            dep_a_retired = Deployment(
                id="dep-a-retired",
                project_id=pid_a,
                model_artifact_id=ok_create.json()["artifact_id"],
                version="v0",
                stage="staging",
                status="retired",
                api_key="sec_live_retired_proj_a_key",
                endpoint_path="/api/v1/predict/dep-a-retired",
            )
            db.add_all([dep_a, dep_a_retired])
            await db.commit()

    asyncio.run(_seed_deployments())

    # Active project key succeeds on own project, fails on Org B project
    assert client.post(
        "/api/v1/sdk/runs",
        headers={"Authorization": "Bearer sec_live_active_proj_a_key"},
        json={"project_id": pid_a, "name": "scoped-dep-run", "problem_type": "classification"},
    ).status_code == 200
    assert client.post(
        "/api/v1/sdk/runs",
        headers={"Authorization": "Bearer sec_live_active_proj_a_key"},
        json={"project_id": pid_b, "name": "cross-proj-dep-run", "problem_type": "classification"},
    ).status_code == 403
    # Retired deployment key rejected
    assert client.post(
        "/api/v1/sdk/runs",
        headers={"Authorization": "Bearer sec_live_retired_proj_a_key"},
        json={"project_id": pid_a, "name": "retired-dep-run", "problem_type": "classification"},
    ).status_code == 403


def test_sdk_artifact_rejects_disallowed_formats_oversized_and_quota_exceeded(isolated_env, monkeypatch):
    """SEC-01: Reject unsafe formats (.joblib/.pt), oversized payloads, and over-quota uploads."""
    client, _, _, _ = isolated_env
    from routers import sdk as sdk_router

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "quota@example.com", "password": "Password123!", "org_name": "Quota Org"},
    ).json()
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    pid = client.post("/api/v1/projects", headers=hdr, json={"name": "SDK Quota Proj"}).json()["id"]
    run_id = client.post(
        "/api/v1/sdk/runs",
        headers=hdr,
        json={"project_id": pid, "name": "run-formats", "problem_type": "classification"},
    ).json()["run_id"]

    for bad_fmt in ("joblib", "pt", "pth", "pkl", "pickle", "exe"):
        resp = client.post(
            f"/api/v1/sdk/runs/{run_id}/artifact",
            headers=hdr,
            data={"artifact_format": bad_fmt},
            files={"file": (f"model.{bad_fmt}", b"arbitrary-bytes", "application/octet-stream")},
        )
        assert resp.status_code == 422, f"{bad_fmt} should be rejected, got {resp.status_code}"

    # Size limit enforcement
    monkeypatch.setattr(sdk_router, "MAX_SDK_ARTIFACT_BYTES", 64)
    oversized = client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        headers=hdr,
        data={"artifact_format": "onnx"},
        files={"file": ("model.onnx", b"x" * 128, "application/octet-stream")},
    )
    assert oversized.status_code == 413

    # Quota limit enforcement (free tier max_csv_size_mb = 10MB, lower limit via quota check mock/small limit)
    monkeypatch.setattr(sdk_router, "MAX_SDK_ARTIFACT_BYTES", 25 * 1024 * 1024)
    over_quota = client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        headers=hdr,
        data={"artifact_format": "onnx"},
        files={"file": ("model.onnx", b"x" * (11 * 1024 * 1024), "application/octet-stream")},
    )
    assert over_quota.status_code == 402


def test_storage_path_traversal_and_symlink_escapes_blocked(isolated_env, tmp_path):
    """SEC-03: Block traversal, absolute paths, Windows separators, invalid buckets, and symlink escapes."""
    _, _, _, storage_dir = isolated_env

    # Valid round-trip still works
    key = "projects/p1/models/r1/artifact.onnx"
    s3.upload_file(b"onnx-data", settings.S3_BUCKET_MODELS, key)
    assert s3.file_exists(settings.S3_BUCKET_MODELS, key) is True
    assert s3.download_file(settings.S3_BUCKET_MODELS, key) == b"onnx-data"
    s3.delete_file(settings.S3_BUCKET_MODELS, key)
    assert s3.file_exists(settings.S3_BUCKET_MODELS, key) is False

    bad_keys = [
        "../../outside.txt",
        "projects/../../outside.txt",
        "/etc/passwd",
        "\\Windows\\System32\\config",
        "projects\\p1\\model.onnx",
        "C:\\temp\\evil.txt",
        "C:evil.txt",
        "./secret.txt",
        "projects//model.onnx",
        "bad\x00key.onnx",
    ]
    for evil_key in bad_keys:
        with pytest.raises(ValueError):
            s3.upload_file(b"evil", settings.S3_BUCKET_MODELS, evil_key)
        with pytest.raises(ValueError):
            s3.download_file(settings.S3_BUCKET_MODELS, evil_key)
        with pytest.raises(ValueError):
            s3.delete_file(settings.S3_BUCKET_MODELS, evil_key)
        with pytest.raises(ValueError):
            s3.file_exists(settings.S3_BUCKET_MODELS, evil_key)

    for bad_bucket in ("../evil", "a/b", "a\\b", ""):
        with pytest.raises(ValueError):
            s3.upload_file(b"evil", bad_bucket, "ok.txt")

    # Symlink / junction escape test
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("TOP_SECRET", encoding="utf-8")
    bucket_dir = storage_dir / settings.S3_BUCKET_MODELS / "projects"
    bucket_dir.mkdir(parents=True, exist_ok=True)
    symlink_path = bucket_dir / "escape_link"
    try:
        os.symlink(str(tmp_path), str(symlink_path), target_is_directory=True)
    except (OSError, NotImplementedError):
        import subprocess
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(symlink_path), str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Failed to create symlink/junction: {res.stderr}"

    with pytest.raises(ValueError):
        s3.download_file(settings.S3_BUCKET_MODELS, "projects/escape_link/outside_secret.txt")
    with pytest.raises(ValueError):
        s3.upload_file(b"overwrite", settings.S3_BUCKET_MODELS, "projects/escape_link/outside_secret.txt")
    assert outside_file.read_text(encoding="utf-8") == "TOP_SECRET"
