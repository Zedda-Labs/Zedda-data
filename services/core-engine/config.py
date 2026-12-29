"""
AutoSage Core Engine — Configuration
Reads all settings from environment variables (or .env file via python-dotenv).
"""

import os
import pathlib
from typing import List
from urllib.parse import urlparse
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_app_version() -> str:
    """Resolve the single canonical product version from the repository/bundle VERSION file."""
    here = pathlib.Path(__file__).resolve()
    candidates = [here.parent / "VERSION"]  # Packaged inside zedda_data/_engine/VERSION
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "VERSION")  # Monorepo root VERSION
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    return (os.getenv("APP_VERSION") or "").strip() or "0.5.0"


_WEAK_PLACEHOLDER_SECRETS = frozenset({
    "change-me-to-a-long-random-secret-key",
    "change-me-to-a-long-random-secret-key-for-production",
    "autosage-production-secret-key-change-me",
    "change-me-to-a-dedicated-fernet-encryption-key",
    "change-this-in-production-use-strong-random-key",
    "secret",
    "changeme",
    "change-me",
    "default",
    "password",
})

_WEAK_SERVICE_PASSWORDS = frozenset({
    "",
    "autosage",
    "postgres",
    "minioadmin",
    "password",
    "admin",
    "redis",
    "changeme",
    "change-me",
})


_LOCAL_BIND_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def is_local_bind_host(host: str) -> bool:
    """Return True only when the configured bind host is strictly local loopback."""
    return (host or "").strip().lower() in _LOCAL_BIND_HOSTS


class Settings(BaseSettings):
    # Server
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    ENV: str = "development"
    PUBLIC_API_URL: str = "http://localhost:8000"
    SECRET_KEY: str = "change-me-to-a-long-random-secret-key"
    STATIC_UI_DIR: str = ""
    ZEDDA_DATA_DIR: str = ""

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./autosage.db"

    # Object Storage
    S3_ENDPOINT_URL: str = "http://localhost:9000"
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin"
    S3_BUCKET_DATASETS: str = "autosage-datasets"
    S3_BUCKET_MODELS: str = "autosage-models"
    S3_REGION: str = "us-east-1"
    S3_STRICT_MODE: bool | None = None
    S3_CONNECT_TIMEOUT_SECONDS: float = 5.0
    S3_READ_TIMEOUT_SECONDS: float = 60.0
    S3_MAX_ATTEMPTS: int = 3
    S3_RETRY_BACKOFF_SECONDS: float = 0.25
    LOCAL_STORAGE_DIR: str = str(pathlib.Path(__file__).resolve().parent / "storage_data")

    # Redis & Compute Worker
    REDIS_URL: str = "redis://localhost:6379/0"
    WORKER_MODE: str = "inline"  # "inline" (dev ThreadPoolExecutor) or "redis" (out-of-process ml-worker)
    WORKER_RETRY_MAX_ATTEMPTS: int = 3
    WORKER_RETRY_BASE_DELAY_SECONDS: float = 0.5
    WORKER_VISIBILITY_TIMEOUT_SECONDS: int = 300
    WORKER_SHUTDOWN_GRACE_SECONDS: float = 30.0
    ENABLE_SCHEDULER: bool = True

    # MLflow
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "autosage-automl"

    # CORS & Trusted Proxy / Docs / Rate Limiting (INFRA-07)
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    ENABLE_API_DOCS: bool | None = None
    TRUSTED_PROXY_IPS: str = ""
    CSP_POLICY: str = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self' data:; "
        "connect-src 'self' https: http://localhost:* http://127.0.0.1:*; "
        "frame-ancestors 'none'; "
        "object-src 'none'; "
        "base-uri 'self'"
    )
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_FAIL_CLOSED_IN_PROD: bool = True
    RATE_LIMIT_AUTH_PER_MINUTE: int = 30
    RATE_LIMIT_LOGIN_FAILURES_PER_IP_EMAIL: int = 5
    RATE_LIMIT_PREDICT_PER_MINUTE: int = 300
    RATE_LIMIT_LLM_PER_MINUTE: int = 60
    RATE_LIMIT_GENERAL_PER_MINUTE: int = 600

    # Auth / JWT / Multi-Tenant
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 30
    JWT_REFRESH_EXPIRE_DAYS: int = 14
    JWT_ISSUER: str = "autosage-core"
    JWT_AUDIENCE: str = "autosage-api"
    REQUIRE_AUTH: bool = False  # Set True in production multi-tenant deployments

    # Dedicated Data Encryption & Key Rotation (AUTH-01)
    ENCRYPTION_KEY: str = ""
    ENCRYPTION_FALLBACK_KEYS: str = ""
    ALLOW_LEGACY_SECRET_KEY_DECRYPTION: bool = True

    # Dedicated Artifact Provenance Signing & Key Rotation (SEC-02)
    ARTIFACT_SIGNING_KEY: str = ""
    ARTIFACT_SIGNING_FALLBACK_KEYS: str = ""
    ALLOW_LEGACY_SECRET_KEY_ARTIFACT_VERIFY: bool = True

    # Billing / Webhooks
    STRIPE_API_KEY: str = ""
    STRIPE_WEBHOOK_SECRET: str = ""
    LEMONSQUEEZY_API_KEY: str = ""
    LEMONSQUEEZY_WEBHOOK_SECRET: str = ""

    # LLM Ops Gateway (Optional platform fallback keys; org keys stored encrypted in DB)
    ALLOW_PLATFORM_LLM_KEY_FALLBACK: bool = False
    DEFAULT_MONTHLY_LLM_BUDGET_USD: float = 50.0
    LLM_BUDGET_ALERT_COOLDOWN_SECONDS: int = 3600
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    ANTHROPIC_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"

    # Outbound Network / SSRF Policy (SEC-07) & SQLite Sandbox (SEC-08)
    ALLOW_PRIVATE_NETWORK_EGRESS: bool = False
    ALLOW_LOCAL_OLLAMA: bool = True
    SQLITE_CONNECTOR_ALLOWED_DIR: str = ""
    S3_CONNECTOR_ALLOWED_HOSTS: str = ""
    MONGODB_SRV_ALLOWED_HOSTS: str = ""

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def encryption_fallback_keys_list(self) -> List[str]:
        return [k.strip() for k in self.ENCRYPTION_FALLBACK_KEYS.split(",") if k.strip()]

    @property
    def artifact_signing_fallback_keys_list(self) -> List[str]:
        return [k.strip() for k in self.ARTIFACT_SIGNING_FALLBACK_KEYS.split(",") if k.strip()]

    @property
    def s3_connector_allowed_hosts_list(self) -> List[str]:
        return [h.strip().lower() for h in self.S3_CONNECTOR_ALLOWED_HOSTS.split(",") if h.strip()]

    @property
    def mongodb_srv_allowed_hosts_list(self) -> List[str]:
        return [h.strip().lower() for h in self.MONGODB_SRV_ALLOWED_HOSTS.split(",") if h.strip()]

    @property
    def is_development(self) -> bool:
        return (self.ENV or "").strip().lower() == "development"

    @property
    def is_test(self) -> bool:
        return (self.ENV or "").strip().lower() == "test"

    @property
    def is_production(self) -> bool:
        return (self.ENV or "").strip().lower() == "production"

    @property
    def docs_enabled(self) -> bool:
        if self.ENABLE_API_DOCS is not None:
            return bool(self.ENABLE_API_DOCS)
        return not self.is_production

    @property
    def trusted_proxy_ips_list(self) -> List[str]:
        return [p.strip() for p in self.TRUSTED_PROXY_IPS.split(",") if p.strip()]

    @property
    def is_s3_strict(self) -> bool:
        """Strictly fail on S3 errors instead of falling back to local disk."""
        if self.S3_STRICT_MODE is not None:
            return bool(self.S3_STRICT_MODE)
        return bool(self.is_production and (self.S3_ENDPOINT_URL or "").strip())

    def validate_network_security(self) -> None:
        """Refuse to expose any non-local bind host unless login and strong JWT secret are enabled."""
        if is_local_bind_host(self.HOST):
            return
        if not self.REQUIRE_AUTH:
            raise RuntimeError(
                f"Refusing to start on non-local host '{self.HOST}' without authentication: "
                "set REQUIRE_AUTH=true or bind HOST=127.0.0.1."
            )
        secret_key = (self.SECRET_KEY or "").strip()
        if not secret_key or secret_key.lower() in _WEAK_PLACEHOLDER_SECRETS or len(secret_key) < 32:
            raise RuntimeError(
                f"Refusing to start on non-local host '{self.HOST}': "
                "SECRET_KEY must be set to a strong non-placeholder secret (>= 32 characters)."
            )

    def validate_production_security(self) -> None:
        """Fail fast on insecure defaults or missing secrets when running in production."""
        if not self.is_production:
            return

        errors: List[str] = []

        secret_key = (self.SECRET_KEY or "").strip()
        if not secret_key or secret_key.lower() in _WEAK_PLACEHOLDER_SECRETS or len(secret_key) < 32:
            errors.append("SECRET_KEY must be set to a strong non-placeholder secret (>= 32 characters)")

        enc_key = (self.ENCRYPTION_KEY or "").strip()
        if not enc_key or enc_key.lower() in _WEAK_PLACEHOLDER_SECRETS or len(enc_key) < 32:
            errors.append("ENCRYPTION_KEY must be set to a strong dedicated key (>= 32 characters or Fernet key)")
        elif secret_key and enc_key == secret_key:
            errors.append("ENCRYPTION_KEY must be distinct from JWT SECRET_KEY")

        art_key = (self.ARTIFACT_SIGNING_KEY or "").strip()
        if not art_key or art_key.lower() in _WEAK_PLACEHOLDER_SECRETS or len(art_key) < 32:
            errors.append("ARTIFACT_SIGNING_KEY must be set to a strong dedicated key (>= 32 characters)")
        elif secret_key and art_key == secret_key:
            errors.append("ARTIFACT_SIGNING_KEY must be distinct from JWT SECRET_KEY")
        elif enc_key and art_key == enc_key:
            errors.append("ARTIFACT_SIGNING_KEY must be distinct from ENCRYPTION_KEY")

        if not self.REQUIRE_AUTH:
            errors.append("REQUIRE_AUTH must be true in production")

        db_url = (self.DATABASE_URL or "").strip()
        if db_url:
            parsed_db = urlparse(db_url)
            if (parsed_db.scheme or "").lower().startswith("postgres"):
                db_user = (parsed_db.username or "").strip().lower()
                db_pass = parsed_db.password or ""
                if not db_pass or db_pass.strip().lower() in _WEAK_SERVICE_PASSWORDS or (
                    db_user == "autosage" and db_pass == "autosage"
                ):
                    errors.append("DATABASE_URL PostgreSQL password must not be empty or a default/weak password")

        if (self.S3_ENDPOINT_URL or "").strip():
            s3_access = (self.S3_ACCESS_KEY or "").strip()
            s3_secret = (self.S3_SECRET_KEY or "").strip()
            if not s3_access or s3_access.lower() == "minioadmin":
                errors.append("S3_ACCESS_KEY must not be empty or the default 'minioadmin'")
            if (
                not s3_secret
                or s3_secret.lower() in _WEAK_SERVICE_PASSWORDS
                or s3_secret.lower() in _WEAK_PLACEHOLDER_SECRETS
                or len(s3_secret) < 12
            ):
                errors.append("S3_SECRET_KEY must not be empty, default 'minioadmin', or shorter than 12 characters")

        if (self.WORKER_MODE or "").strip().lower() == "redis":
            redis_url = (self.REDIS_URL or "").strip()
            parsed_redis = urlparse(redis_url) if redis_url else None
            redis_pass = (parsed_redis.password or "") if parsed_redis else ""
            if not redis_url or not redis_pass or redis_pass.strip().lower() in _WEAK_SERVICE_PASSWORDS:
                errors.append("REDIS_URL must include strong authentication credentials when WORKER_MODE=redis in production")

        if errors:
            raise RuntimeError("Production security configuration invalid: " + "; ".join(errors))

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
