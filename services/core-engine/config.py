"""
AutoSage Core Engine — Configuration
Reads all settings from environment variables (or .env file via python-dotenv).
"""

import pathlib
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List


class Settings(BaseSettings):
    # Server
    HOST: str = "0.0.0.0"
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
    LOCAL_STORAGE_DIR: str = str(pathlib.Path(__file__).resolve().parent / "storage_data")

    # Redis & Compute Worker
    REDIS_URL: str = "redis://localhost:6379/0"
    WORKER_MODE: str = "inline"  # "inline" (dev ThreadPoolExecutor) or "redis" (out-of-process ml-worker)
    ENABLE_SCHEDULER: bool = True

    # MLflow
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "autosage-automl"

    # CORS
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Auth / JWT / Multi-Tenant
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 10080  # 7 days
    REQUIRE_AUTH: bool = False  # Set True in production multi-tenant deployments

    # Dedicated Data Encryption & Key Rotation (AUTH-01)
    ENCRYPTION_KEY: str = ""
    ENCRYPTION_FALLBACK_KEYS: str = ""
    ALLOW_LEGACY_SECRET_KEY_DECRYPTION: bool = True

    # Billing / Webhooks
    STRIPE_API_KEY: str = ""
    STRIPE_WEBHOOK_SECRET: str = ""
    LEMONSQUEEZY_API_KEY: str = ""
    LEMONSQUEEZY_WEBHOOK_SECRET: str = ""

    # LLM Ops Gateway (Optional platform fallback keys; org keys stored encrypted in DB)
    DEFAULT_MONTHLY_LLM_BUDGET_USD: float = 50.0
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

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def encryption_fallback_keys_list(self) -> List[str]:
        return [k.strip() for k in self.ENCRYPTION_FALLBACK_KEYS.split(",") if k.strip()]

    @property
    def is_development(self) -> bool:
        return (self.ENV or "").strip().lower() == "development"

    @property
    def is_production(self) -> bool:
        return (self.ENV or "").strip().lower() == "production"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
