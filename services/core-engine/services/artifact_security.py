"""
AutoSage Core Engine — Artifact Provenance & Integrity Verification (SEC-02)
Prevents untrusted or tampered serialized artifacts from reaching deserializers.
"""

import hashlib
import hmac
from typing import Optional

from config import settings

_SIG_PREFIX = b"ASGSIG1:"
_SIG_HEX_LEN = 64
_TOTAL_HEADER_LEN = len(_SIG_PREFIX) + _SIG_HEX_LEN + 1  # "ASGSIG1:" + 64 hex + ":"


def _artifact_hmac_key() -> bytes:
    secret = (settings.SECRET_KEY or "").encode("utf-8")
    return hashlib.sha256(b"autosage-artifact-provenance-v1:" + secret).digest()


def sign_artifact_bytes(payload: bytes) -> bytes:
    """Wrap internally serialized model/split bytes with an HMAC-SHA256 provenance envelope."""
    mac = hmac.new(_artifact_hmac_key(), payload, hashlib.sha256).hexdigest().encode("ascii")
    return _SIG_PREFIX + mac + b":" + payload


def verify_artifact_bytes(envelope: bytes) -> bytes:
    """
    Strictly verify HMAC-SHA256 provenance before any deserialization.
    Never falls back to loading unsigned or tampered artifacts.
    """
    if not isinstance(envelope, (bytes, bytearray)) or len(envelope) <= _TOTAL_HEADER_LEN:
        raise ValueError("Untrusted model artifact: missing provenance signature")

    raw = bytes(envelope)
    if not raw.startswith(_SIG_PREFIX) or raw[len(_SIG_PREFIX) + _SIG_HEX_LEN : _TOTAL_HEADER_LEN] != b":":
        raise ValueError("Untrusted model artifact: invalid provenance envelope")

    provided_mac = raw[len(_SIG_PREFIX) : len(_SIG_PREFIX) + _SIG_HEX_LEN]
    payload = raw[_TOTAL_HEADER_LEN:]
    expected_mac = hmac.new(_artifact_hmac_key(), payload, hashlib.sha256).hexdigest().encode("ascii")
    if not hmac.compare_digest(provided_mac, expected_mac):
        raise ValueError("Untrusted model artifact: signature verification failed")

    return payload


def assert_trusted_tabular_artifact(artifact, run=None) -> None:
    """Verify DB provenance for internally trained tabular joblib artifacts."""
    if artifact is None or not getattr(artifact, "storage_key", None):
        raise ValueError("Model artifact not found in storage")
    if getattr(artifact, "artifact_format", None) != "joblib":
        raise ValueError(
            f"Artifact format '{getattr(artifact, 'artifact_format', None)}' cannot be loaded via Python pipeline runtime"
        )
    if getattr(artifact, "framework", None) == "custom":
        raise ValueError("External custom SDK artifacts are not eligible for Python pickle pipeline loading")
    if run is not None and getattr(run, "dataset_id", None) is None:
        raise ValueError("Artifacts without an internal dataset training run are not trusted for joblib loading")


def assert_trusted_vision_artifact(artifact, run=None) -> None:
    """Verify DB provenance for internally trained PyTorch vision checkpoints."""
    if artifact is None or not getattr(artifact, "storage_key", None):
        raise ValueError("Vision model artifact not found in storage")
    if getattr(artifact, "artifact_format", None) != "torch_state" or getattr(artifact, "problem_type", None) != "vision":
        raise ValueError("Artifact is not a trusted internal PyTorch vision checkpoint")
    if getattr(artifact, "framework", None) == "custom":
        raise ValueError("External custom SDK artifacts are not eligible for vision checkpoint loading")
    if run is not None and getattr(run, "dataset_id", None) is None:
        raise ValueError("Vision artifacts without an internal dataset training run are not trusted")
