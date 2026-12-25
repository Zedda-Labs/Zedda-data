import asyncio
import base64
import hashlib
from cryptography.fernet import Fernet
import pytest

from config import settings
from helpers import isolated_app_client
from services import auth_service, llm_gateway_service
from routers import llm_ops


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec09_auth01_") as env:
        yield env


def test_studio_chat_rejects_sensitive_context_fields_and_masks_tokens(isolated_env, monkeypatch):
    """SEC-09: Reject apiKey/token/curlExample in StudioChatRequest and mask any secret tokens in prompts/logs."""
    client, _, _, _ = isolated_env

    captured = {}

    async def _fake_creds(db, org_id, provider):
        return ("sk-provider-test", None) if provider == "openai" else (None, None)

    async def _fake_invoke(provider, model, messages, **kwargs):
        captured["messages"] = messages
        return {
            "choices": [{"message": {"content": "Best model is Random Forest."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "latency_ms": 5.0,
        }

    monkeypatch.setattr(llm_ops, "_resolve_provider_credentials", _fake_creds)
    monkeypatch.setattr(llm_gateway_service, "invoke_llm_provider", _fake_invoke)

    # 1. Unexpected / sensitive deployment fields in context MUST be rejected with 422
    for bad_dep in (
        {"id": "d1", "modelName": "M", "apiKey": "sec_live_1234567890"},
        {"id": "d1", "modelName": "M", "curlExample": "curl -H 'Authorization: Bearer sec_live_123'"},
        {"id": "d1", "modelName": "M", "unexpected_secret": "abc"},
    ):
        r_bad = client.post(
            "/api/v1/llm/studio-chat",
            json={
                "question": "What is my model status?",
                "context": {"projectName": "P", "deployments": [bad_dep]},
                "history": [],
            },
        )
        assert r_bad.status_code == 422, f"Expected 422 for {bad_dep}, got {r_bad.status_code}"

    # Nested sensitive key inside dataset/profile is also rejected
    r_nested = client.post(
        "/api/v1/llm/studio-chat",
        json={
            "question": "Summarize dataset",
            "context": {"projectName": "P", "dataset": {"name": "d.csv", "access_token": "tok_123"}},
            "history": [],
        },
    )
    assert r_nested.status_code == 422

    # Sensitive metadata or unexpected keys in chat history MUST also be rejected
    r_hist = client.post(
        "/api/v1/llm/studio-chat",
        json={
            "question": "Summarize dataset",
            "context": {"projectName": "P"},
            "history": [{"role": "user", "content": "hi", "context": {"apiKey": "sec_live_123"}}],
        },
    )
    assert r_hist.status_code == 422

    # 2. Safe non-secret deployment context works and redacts any accidental secret token in question
    r_ok = client.post(
        "/api/v1/llm/studio-chat",
        json={
            "question": "Compare deployment v2 using sec_live_ACCIDENTAL_LEAK_TOKEN_99",
            "context": {
                "projectName": "Churn Studio",
                "currentStage": "deploy",
                "deployments": [
                    {
                        "id": "dep-1",
                        "modelName": "Random Forest",
                        "version": "v2",
                        "stage": "production",
                        "status": "active",
                        "predictionCount": 120,
                    }
                ],
            },
            "history": [],
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    outbound_text = "\n".join(m["content"] for m in captured["messages"])
    assert "sec_live_ACCIDENTAL_LEAK_TOKEN_99" not in outbound_text
    assert "Random Forest" in outbound_text

    # Verify stored LLMRequestLog prompt_preview is also redacted
    ana = client.get("/api/v1/llm/analytics").json()
    assert len(ana["recent_logs"]) >= 1
    assert "sec_live_ACCIDENTAL_LEAK_TOKEN_99" not in (ana["recent_logs"][0]["prompt_preview"] or "")


def test_dedicated_encryption_key_separation_legacy_migration_and_rotation(isolated_env, monkeypatch):
    """AUTH-01: Dedicated ENCRYPTION_KEY, MultiFernet rotation, legacy SECRET_KEY decryption, and prod fail-fast."""
    _, _, session_factory, _ = isolated_env

    jwt_secret = "jwt-signing-secret-distinct-and-long-enough-123456"
    key_v1 = Fernet.generate_key().decode("ascii")
    key_v2 = Fernet.generate_key().decode("ascii")

    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "SECRET_KEY", jwt_secret)
    monkeypatch.setattr(settings, "ENCRYPTION_KEY", key_v1)
    monkeypatch.setattr(settings, "ENCRYPTION_FALLBACK_KEYS", "")
    monkeypatch.setattr(settings, "ALLOW_LEGACY_SECRET_KEY_DECRYPTION", True)

    # 1. Encrypt with dedicated key_v1 — JWT SECRET_KEY alone CANNOT decrypt it!
    ct_v1 = auth_service.encrypt_secret("db-password-v1")
    assert auth_service.decrypt_secret(ct_v1) == "db-password-v1"
    legacy_fernet = Fernet(base64.urlsafe_b64encode(hashlib.sha256(jwt_secret.encode("utf-8")).digest()))
    with pytest.raises(Exception):
        legacy_fernet.decrypt(ct_v1.encode("utf-8"))

    # 2. Legacy ciphertext created by old SECRET_KEY-coupled Fernet still decrypts when ALLOW_LEGACY_SECRET_KEY_DECRYPTION=True
    ct_legacy = legacy_fernet.encrypt(b"legacy-webhook-url").decode("utf-8")
    assert auth_service.decrypt_secret(ct_legacy) == "legacy-webhook-url"

    # 3. Rotate primary key to key_v2 with key_v1 in ENCRYPTION_FALLBACK_KEYS
    monkeypatch.setattr(settings, "ENCRYPTION_KEY", key_v2)
    monkeypatch.setattr(settings, "ENCRYPTION_FALLBACK_KEYS", key_v1)
    assert auth_service.decrypt_secret(ct_v1) == "db-password-v1"
    assert auth_service.decrypt_secret(ct_legacy) == "legacy-webhook-url"

    # Rotate DB records onto key_v2, then drop fallback & legacy decryption -> still decryptable!
    from models.orm_models import DataConnection, Project

    async def _seed_and_rotate():
        async with session_factory() as db:
            proj = Project(id="rot-proj", name="Rotation Proj")
            conn = DataConnection(
                id="rot-conn",
                project_id="rot-proj",
                name="LegacyPG",
                connector_type="postgres",
                encrypted_config=ct_legacy,
            )
            db.add_all([proj, conn])
            await db.flush()
            counts = await auth_service.rotate_all_encrypted_records(db)
            await db.commit()
            assert counts["data_connections"] == 1
            refreshed = await db.get(DataConnection, "rot-conn")
            return refreshed.encrypted_config

    rotated_ct = asyncio.run(_seed_and_rotate())

    monkeypatch.setattr(settings, "ENCRYPTION_FALLBACK_KEYS", "")
    monkeypatch.setattr(settings, "ALLOW_LEGACY_SECRET_KEY_DECRYPTION", False)
    assert auth_service.decrypt_secret(rotated_ct) == "legacy-webhook-url"

    # 4. Production fails safely when ENCRYPTION_KEY is missing, weak, or equal to SECRET_KEY
    monkeypatch.setattr(settings, "ENV", "production")
    monkeypatch.setattr(settings, "ENCRYPTION_KEY", "")
    with pytest.raises(RuntimeError, match="ENCRYPTION_KEY"):
        auth_service.encrypt_secret("x")

    monkeypatch.setattr(settings, "ENCRYPTION_KEY", jwt_secret)
    with pytest.raises(RuntimeError, match="distinct"):
        auth_service.encrypt_secret("x")

    monkeypatch.setattr(settings, "ENCRYPTION_KEY", key_v2)
    assert auth_service.decrypt_secret(rotated_ct) == "legacy-webhook-url"
