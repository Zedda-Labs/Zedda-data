import io
from collections import deque
import joblib
import pytest
import torch

from config import settings
from helpers import isolated_app_client
from services import artifact_security, cv_service, ml_service
import storage as s3


class _HarmlessCustomGlobal:
    """Non-tensor global used solely to verify torch.load(weights_only=True) rejects unsupported types."""
    def __init__(self, x=1):
        self.x = x


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec02_") as env:
        yield env


def test_unsigned_or_tampered_joblib_rejected_before_joblib_load(monkeypatch):
    """SEC-02: Untrusted/tampered joblib bytes are rejected before joblib.load is ever invoked."""
    called = []

    def _forbidden_load(*args, **kwargs):
        called.append(True)
        raise AssertionError("joblib.load MUST NOT be called on untrusted bytes")

    monkeypatch.setattr(joblib, "load", _forbidden_load)

    # 1. Raw unsigned pickle bytes (even valid joblib dump without signature)
    buf = io.BytesIO()
    joblib.dump({"safe": [1, 2, 3]}, buf)
    with pytest.raises(ValueError, match="provenance|signature"):
        ml_service.deserialize_pipeline(buf.getvalue())
    assert called == []

    # 2. Signed artifact whose payload/signature is tampered
    signed = ml_service._serialize_pipeline({"ok": 1})
    tampered = signed[:-1] + (b"A" if signed[-1:] != b"A" else b"B")
    with pytest.raises(ValueError, match="signature"):
        ml_service.deserialize_pipeline(tampered)
    assert called == []


def test_vision_checkpoint_requires_provenance_and_weights_only(monkeypatch):
    """SEC-02: Unsigned checkpoints fail before torch.load; unsupported globals fail under weights_only=True with no fallback."""
    called = []
    real_torch_load = torch.load

    def _spy_torch_load(*args, **kwargs):
        called.append(kwargs.get("weights_only"))
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)

    # 1. Unsigned checkpoint rejected prior to torch.load
    raw_buf = io.BytesIO()
    torch.save({"state_dict": {}, "class_names": ["a"], "architecture": "compact_cnn"}, raw_buf)
    with pytest.raises(ValueError, match="provenance|signature"):
        cv_service.load_vision_checkpoint(raw_buf.getvalue())
    assert called == []

    # 2. Even if signed, a checkpoint containing an unsupported non-tensor global MUST fail under weights_only=True (no fallback!)
    bad_global_buf = io.BytesIO()
    torch.save(
        {
            "state_dict": {},
            "class_names": ["a"],
            "architecture": "compact_cnn",
            "extra": deque([1, 2]),
        },
        bad_global_buf,
    )
    signed_bad = artifact_security.sign_artifact_bytes(bad_global_buf.getvalue())
    with pytest.raises(Exception):
        cv_service.load_vision_checkpoint(signed_bad)
    # Exactly one torch.load call with weights_only=True — never retried with weights_only=False
    assert called == [True]


def test_external_or_untrusted_artifacts_blocked_at_serving_and_export(isolated_env):
    """SEC-02: External SDK runs or spoofed raw storage artifacts cannot be loaded for inference or ONNX conversion."""
    client, _, session_factory, _ = isolated_env

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "sec02@example.com", "password": "Password123!", "org_name": "Sec02 Org"},
    ).json()
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    pid = client.post("/api/v1/projects", headers=hdr, json={"name": "Sec02 Project"}).json()["id"]

    # Create an external SDK run (dataset_id is None) and upload safe JSON
    sdk_run = client.post(
        "/api/v1/sdk/runs",
        headers=hdr,
        json={"project_id": pid, "name": "ext-json-model", "problem_type": "classification"},
    ).json()
    run_id = sdk_run["run_id"]
    art_id = sdk_run["artifact_id"]
    up = client.post(
        f"/api/v1/sdk/runs/{run_id}/artifact",
        headers=hdr,
        data={"artifact_format": "json"},
        files={"file": ("weights.json", b'{"coef": [1.0]}', "application/json")},
    )
    assert up.status_code == 200

    # Deploying external non-joblib artifact & calling predict MUST be rejected before deserialization
    dep = client.post(
        f"/api/v1/projects/{pid}/deploy",
        headers=hdr,
        json={"model_artifact_id": art_id, "stage": "production"},
    )
    assert dep.status_code == 200
    dep_id = dep.json()["id"]
    dep_key = dep.json()["api_key"]

    pred = client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"features": {"x": 1}},
    )
    assert pred.status_code == 422

    # Export ONNX on non-ONNX external artifact also fails cleanly (422) without calling joblib.load
    exp = client.get(f"/api/v1/export/models/{art_id}/onnx", headers=hdr)
    assert exp.status_code == 422

    # Even if an artifact row is spoofed to artifact_format='joblib' while dataset_id is None (or storage bytes lack signature), it is rejected
    import asyncio
    from models.orm_models import ModelArtifact

    async def _spoof_artifact():
        async with session_factory() as db:
            art = await db.get(ModelArtifact, art_id)
            art.artifact_format = "joblib"
            unsigned_buf = io.BytesIO()
            joblib.dump({"spoof": True}, unsigned_buf)
            s3.upload_file(unsigned_buf.getvalue(), settings.S3_BUCKET_MODELS, art.storage_key)
            await db.commit()

    asyncio.run(_spoof_artifact())

    pred_spoof = client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"features": {"x": 1}},
    )
    assert pred_spoof.status_code == 422
