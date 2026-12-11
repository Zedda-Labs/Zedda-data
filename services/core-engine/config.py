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

    # MLflow
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "autosage-automl"

    # CORS
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Auth / JWT
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 10080  # 7 days

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]

    @property
    def is_development(self) -> bool:
        return self.ENV == "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
