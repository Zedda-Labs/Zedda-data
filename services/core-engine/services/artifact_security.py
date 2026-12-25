"""
AutoSage Core Engine — Artifact Provenance & Integrity Verification (SEC-02)
Prevents untrusted or tampered serialized artifacts from reaching deserializers.
"""

import hashlib
import hmac
from typing import List

from config import settings

_SIG_PREFIX = b"ASGSIG1:"
_SIG_HEX_LEN = 64
_TOTAL_HEADER_LEN = len(_SIG_PREFIX) + _SIG_HEX_LEN + 1  # "ASGSIG1:" + 64 hex + ":"

_PLACEHOLDER_SECRETS = frozenset({
    "change-me-to-a-long-random-secret-key",
    "change-me-to-a-long-random-secret-key-for-production",
    "autosage-production-secret-key-change-me",
    "change-me-to-a-dedicated-fernet-encryption-key",
    "change-me-to-a-dedicated-artifact-signing-key",
    "change-this-in-production-use-strong-random-key",
})


def validate_artifact_signing_config() -> None:
    """Enforce dedicated ARTIFACT_SIGNING_KEY in production (distinct from SECRET_KEY and ENCRYPTION_KEY)."""
    primary = (getattr(settings, "ARTIFACT_SIGNING_KEY", "") or "").strip()
    jwt_secret = (getattr(settings, "SECRET_KEY", "") or "").strip()
    enc_key = (getattr(settings, "ENCRYPTION_KEY", "") or "").strip()
    if settings.is_production:
        if not primary or primary.lower() in _PLACEHOLDER_SECRETS or len(primary) < 32:
            raise RuntimeError(
                "Production misconfiguration: ARTIFACT_SIGNING_KEY must be set to a strong dedicated key (>= 32 chars)"
            )
        if jwt_secret and primary == jwt_secret:
            raise RuntimeError(
                "Production misconfiguration: ARTIFACT_SIGNING_KEY must be distinct from JWT SECRET_KEY"
            )
        if enc_key and primary == enc_key:
            raise RuntimeError(
                "Production misconfiguration: ARTIFACT_SIGNING_KEY must be distinct from ENCRYPTION_KEY"
            )


def _derive_v2_key(raw_key: str) -> bytes:
    return hashlib.sha256(b"autosage-artifact-provenance-v2:" + raw_key.encode("utf-8")).digest()


def _primary_artifact_hmac_key() -> bytes:
    validate_artifact_signing_config()
    primary = (getattr(settings, "ARTIFACT_SIGNING_KEY", "") or "").strip()
    if primary:
        return _derive_v2_key(primary)
    jwt_secret = (getattr(settings, "SECRET_KEY", "") or "").strip()
    return hashlib.sha256(b"autosage-artifact-provenance-dev:" + jwt_secret.encode("utf-8")).digest()


def _verification_keys() -> List[bytes]:
    keys: List[bytes] = [_primary_artifact_hmac_key()]
    for fb in getattr(settings, "artifact_signing_fallback_keys_list", []):
        k = _derive_v2_key(fb)
        if k not in keys:
            keys.append(k)
    if getattr(settings, "ALLOW_LEGACY_SECRET_KEY_ARTIFACT_VERIFY", True):
        jwt_secret = (getattr(settings, "SECRET_KEY", "") or "").strip()
        if jwt_secret:
            legacy_v1 = hashlib.sha256(b"autosage-artifact-provenance-v1:" + jwt_secret.encode("utf-8")).digest()
            if legacy_v1 not in keys:
                keys.append(legacy_v1)
    return keys


def sign_artifact_bytes(payload: bytes) -> bytes:
    """Wrap internally serialized model/split bytes with an HMAC-SHA256 provenance envelope."""
    mac = hmac.new(_primary_artifact_hmac_key(), payload, hashlib.sha256).hexdigest().encode("ascii")
    return _SIG_PREFIX + mac + b":" + payload


def verify_artifact_bytes(envelope: bytes) -> bytes:
    """
    Strictly verify HMAC-SHA256 provenance before any deserialization using the artifact signing keyring.
    Never falls back to loading unsigned or tampered artifacts.
    """
    if not isinstance(envelope, (bytes, bytearray)) or len(envelope) <= _TOTAL_HEADER_LEN:
        raise ValueError("Untrusted model artifact: missing provenance signature")

    raw = bytes(envelope)
    if not raw.startswith(_SIG_PREFIX) or raw[len(_SIG_PREFIX) + _SIG_HEX_LEN : _TOTAL_HEADER_LEN] != b":":
        raise ValueError("Untrusted model artifact: invalid provenance envelope")

    provided_mac = raw[len(_SIG_PREFIX) : len(_SIG_PREFIX) + _SIG_HEX_LEN]
    payload = raw[_TOTAL_HEADER_LEN:]
    for key in _verification_keys():
        expected_mac = hmac.new(key, payload, hashlib.sha256).hexdigest().encode("ascii")
        if hmac.compare_digest(provided_mac, expected_mac):
            return payload

    raise ValueError("Untrusted model artifact: signature verification failed")


def resign_artifact_bytes(envelope: bytes) -> bytes:
    """Verify an existing trusted/legacy artifact under the keyring and re-sign with the active ARTIFACT_SIGNING_KEY."""
    payload = verify_artifact_bytes(envelope)
    return sign_artifact_bytes(payload)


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
