import asyncio
from contextlib import contextmanager
import pathlib
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
import yaml
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from config import Settings, settings
import database
import main


@contextmanager
def _isolated_sqlite_engine(monkeypatch, db_path: pathlib.Path):
    """Bind database.engine cleanly to `db_path` so earlier test mutations never leak."""
    asyncio.run(database.engine.dispose())
    db_url = f"sqlite+aiosqlite:///{db_path.as_posix()}"
    test_engine = database.create_app_engine(db_url, echo=False)

    test_session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )
    monkeypatch.setattr(settings, "DATABASE_URL", db_url)
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "AsyncSessionLocal", test_session_factory)
    monkeypatch.setattr(database, "_is_sqlite", True)
    try:
        yield test_engine
    finally:
        asyncio.run(test_engine.dispose())


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _valid_prod_kwargs(**overrides):
    data = {
        "ENV": "production",
        "SECRET_KEY": "prod-jwt-secret-key-that-is-very-long-and-random-123456",
        "ENCRYPTION_KEY": Fernet.generate_key().decode("ascii"),
        "ARTIFACT_SIGNING_KEY": "prod-artifact-signing-key-distinct-and-random-789012",
        "REQUIRE_AUTH": True,
        "DATABASE_URL": "postgresql+asyncpg://autosage_prod:StrongPgPass!2026@postgres:5432/autosage",
        "S3_ENDPOINT_URL": "http://minio:9000",
        "S3_ACCESS_KEY": "autosage_prod_s3_user",
        "S3_SECRET_KEY": "StrongMinioSecret!2026",
        "WORKER_MODE": "redis",
        "REDIS_URL": "redis://:StrongRedisPass!2026@redis:6379/0",
    }
    data.update(overrides)
    return data


def test_production_validation_rejects_weak_secrets_auth_off_and_default_creds():
    # 1. Weak / placeholder / short SECRET_KEY
    for bad_secret in ("", "short", "autosage-production-secret-key-change-me", "change-me-to-a-long-random-secret-key"):
        s = Settings(**_valid_prod_kwargs(SECRET_KEY=bad_secret))
        with pytest.raises(RuntimeError, match="SECRET_KEY"):
            s.validate_production_security()

    # 2. Missing, weak, or identical ENCRYPTION_KEY
    for bad_enc in ("", "short", "change-me-to-a-dedicated-fernet-encryption-key"):
        s = Settings(**_valid_prod_kwargs(ENCRYPTION_KEY=bad_enc))
        with pytest.raises(RuntimeError, match="ENCRYPTION_KEY"):
            s.validate_production_security()

    same_key = "same-long-key-used-for-both-jwt-and-fernet-is-forbidden-12345"
    s_same = Settings(**_valid_prod_kwargs(SECRET_KEY=same_key, ENCRYPTION_KEY=same_key))
    with pytest.raises(RuntimeError, match="distinct"):
        s_same.validate_production_security()

    # 3. REQUIRE_AUTH=false in production -> rejected
    s_no_auth = Settings(**_valid_prod_kwargs(REQUIRE_AUTH=False))
    with pytest.raises(RuntimeError, match="REQUIRE_AUTH"):
        s_no_auth.validate_production_security()

    # 4. Default Postgres credentials -> rejected
    s_pg = Settings(**_valid_prod_kwargs(DATABASE_URL="postgresql+asyncpg://autosage:autosage@postgres:5432/autosage"))
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        s_pg.validate_production_security()

    # 5. Default MinIO credentials -> rejected
    s_minio = Settings(**_valid_prod_kwargs(S3_ACCESS_KEY="minioadmin", S3_SECRET_KEY="minioadmin"))
    with pytest.raises(RuntimeError, match="S3_"):
        s_minio.validate_production_security()

    # 6. Unauthenticated Redis URL when WORKER_MODE=redis -> rejected
    s_redis = Settings(**_valid_prod_kwargs(WORKER_MODE="redis", REDIS_URL="redis://redis:6379/0"))
    with pytest.raises(RuntimeError, match="REDIS_URL"):
        s_redis.validate_production_security()


def test_production_validation_accepts_secure_config_and_lifespan_fails_fast(tmp_path, monkeypatch):
    # Valid full Postgres+MinIO+Redis production config passes
    valid_settings = Settings(**_valid_prod_kwargs())
    valid_settings.validate_production_security()

    # Development default settings remain usable
    dev_settings = Settings(ENV="development")
    dev_settings.validate_production_security()

    # App lifespan aborts startup when production config is insecure
    monkeypatch.setattr(settings, "ENV", "production")
    monkeypatch.setattr(settings, "REQUIRE_AUTH", False)
    with pytest.raises(RuntimeError, match="REQUIRE_AUTH"):
        with TestClient(main.app):
            pass

    # App lifespan succeeds when strong production settings are supplied
    db_file = tmp_path / "prod_valid.db"
    monkeypatch.setattr(settings, "ENV", "production")
    monkeypatch.setattr(settings, "REQUIRE_AUTH", True)
    monkeypatch.setattr(settings, "SECRET_KEY", "prod-jwt-secret-key-that-is-very-long-and-random-123456")
    monkeypatch.setattr(settings, "ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setattr(settings, "ARTIFACT_SIGNING_KEY", "prod-artifact-signing-key-distinct-and-random-789012")
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")
    monkeypatch.setattr(settings, "WORKER_MODE", "inline")
    monkeypatch.setattr(settings, "ENABLE_SCHEDULER", False)

    with _isolated_sqlite_engine(monkeypatch, db_file):
        with TestClient(main.app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200


def test_docker_compose_and_env_example_enforce_secure_defaults():
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_text)
    services = compose["services"]

    # No hardcoded default secrets anywhere in compose
    assert "autosage-production-secret-key-change-me" not in compose_text
    assert "autosage:autosage@" not in compose_text
    assert "minioadmin" not in compose_text

    # Internal infrastructure services must not expose host ports by default
    for internal_svc in ("postgres", "minio", "redis"):
        assert "ports" not in services[internal_svc], f"{internal_svc} should not publish ports by default"

    assert services["core-engine"]["ports"] == ["8000:8000"]
    assert services["web"]["ports"] == ["3000:3000"]

    # Redis auth configured
    redis_cmd = " ".join(services["redis"]["command"])
    assert "--requirepass" in redis_cmd
    redis_env = "\n".join(services["redis"]["environment"])
    assert "REDIS_PASSWORD=" in redis_env
    assert "REDISCLI_AUTH=" in redis_env

    # Core engine & worker enforce REQUIRE_AUTH:-true, dedicated ENCRYPTION_KEY, authenticated Redis & DB URLs
    for app_svc in ("core-engine", "ml-worker"):
        env_block = "\n".join(services[app_svc]["environment"])
        assert "SECRET_KEY=${SECRET_KEY:?Set SECRET_KEY in .env}" in env_block
        assert "ENCRYPTION_KEY=${ENCRYPTION_KEY:?Set ENCRYPTION_KEY in .env}" in env_block
        assert "ARTIFACT_SIGNING_KEY=${ARTIFACT_SIGNING_KEY:?Set ARTIFACT_SIGNING_KEY in .env}" in env_block
        assert "ENCRYPTION_FALLBACK_KEYS=" in env_block
        assert "ALLOW_LEGACY_SECRET_KEY_DECRYPTION=" in env_block
        assert "ARTIFACT_SIGNING_FALLBACK_KEYS=" in env_block
        assert "ALLOW_LEGACY_SECRET_KEY_ARTIFACT_VERIFY=" in env_block
        assert "REQUIRE_AUTH=${REQUIRE_AUTH:-true}" in env_block
        assert "REDIS_URL=redis://:${REDIS_PASSWORD}@redis:6379/0" in env_block
        assert "S3_ACCESS_KEY=${MINIO_ROOT_USER}" in env_block
        assert "S3_SECRET_KEY=${MINIO_ROOT_PASSWORD}" in env_block

    root_env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "REQUIRE_AUTH=true" in root_env_example
    assert "ENCRYPTION_KEY=" in root_env_example
    assert "ARTIFACT_SIGNING_KEY=" in root_env_example
    assert "REDIS_PASSWORD=" in root_env_example
    assert "POSTGRES_PASSWORD=autosage" not in root_env_example
    assert "MINIO_ROOT_PASSWORD=minioadmin" not in root_env_example


def test_ml_worker_startup_logs_redact_redis_password(tmp_path, monkeypatch, caplog):
    """INFRA-01 follow-up: ml-worker run_worker_loop never logs plaintext REDIS_URL password."""
    import logging
    import sys

    worker_dir = str(REPO_ROOT / "services" / "ml-worker")
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    import worker as ml_worker

    secret_pw = "SuperSecretRedisPass_2026_Canary"
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "REDIS_URL", f"redis://default:{secret_pw}@redis.internal:6379/0")
    monkeypatch.setattr(settings, "ENABLE_SCHEDULER", False)

    class _FakeAsyncRedis:
        async def lrange(self, *a, **kw):
            return []

        async def zrangebyscore(self, *a, **kw):
            return []

        async def blmove(self, *a, **kw):
            return None

        async def aclose(self):
            return None

    class _FakeAsyncPool:
        async def disconnect(self):
            return None

    monkeypatch.setattr(ml_worker, "_create_async_redis_client", lambda: (_FakeAsyncPool(), _FakeAsyncRedis()))

    with _isolated_sqlite_engine(monkeypatch, tmp_path / "w.db"):
        with caplog.at_level(logging.INFO, logger="autosage.ml_worker"):
            asyncio.run(ml_worker.run_worker_loop(once=True))

    logged_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "AutoSage ML Worker listening on Redis queue" in logged_text
    assert secret_pw not in logged_text
    assert "redis://default:***@redis.internal:6379/0" in logged_text
