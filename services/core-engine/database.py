"""
AutoSage Core Engine — Database Layer
Uses SQLAlchemy 2.0 async with PostgreSQL (production) or SQLite (local dev).
"""

from typing import AsyncGenerator
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool, StaticPool
from config import settings


def create_app_engine(database_url: str, *, echo: bool = False):
    """Create the async SQLAlchemy engine with transaction-safe SQLite settings.

    File-backed SQLite must use NullPool (not StaticPool) so concurrent async sessions
    never share a single DBAPI connection and roll back or expose each other's
    uncommitted writes. StaticPool is reserved strictly for in-memory SQLite.
    """
    is_sqlite = database_url.startswith("sqlite")
    is_memory = is_sqlite and (":memory:" in database_url or "mode=memory" in database_url.lower())

    engine_kwargs = {
        "echo": echo,
        "pool_pre_ping": not is_sqlite,
    }
    if is_sqlite:
        engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        engine_kwargs["poolclass"] = StaticPool if is_memory else NullPool

    configured_engine = create_async_engine(database_url, **engine_kwargs)

    if is_sqlite:
        @event.listens_for(configured_engine.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=30000")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return configured_engine


_is_sqlite = settings.DATABASE_URL.startswith("sqlite")
engine = create_app_engine(settings.DATABASE_URL, echo=settings.is_development)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base — all models inherit from this."""
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency — yields an async DB session per request.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def _ensure_sqlite_columns(conn, table_name: str, columns: dict[str, str]):
    """Add missing columns safely on existing local dev SQLite databases."""
    from sqlalchemy import text
    res = await conn.execute(text(f"PRAGMA table_info({table_name})"))
    existing = {row[1] for row in res.fetchall()}
    for col_name, col_type in columns.items():
        if col_name not in existing:
            await conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}"))


async def create_tables():
    """Create all tables on startup and ensure additive dev SQLite columns exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if _is_sqlite:
            await _ensure_sqlite_columns(conn, "users", {
                "role": "VARCHAR DEFAULT 'admin'",
            })
            await _ensure_sqlite_columns(conn, "organizations", {
                "slug": "VARCHAR",
                "plan_tier": "VARCHAR DEFAULT 'free'",
                "owner_id": "VARCHAR",
            })
            await _ensure_sqlite_columns(conn, "datasets", {
                "modality": "VARCHAR DEFAULT 'tabular'",
                "metadata_json": "JSON",
                "parent_dataset_id": "VARCHAR",
                "duration_ms": "FLOAT DEFAULT 0.0",
                "cache_key": "VARCHAR",
            })
            await _ensure_sqlite_columns(conn, "model_artifacts", {
                "target_classes_json": "JSON",
                "explainability_json": "JSON",
                "framework": "VARCHAR DEFAULT 'sklearn'",
                "artifact_format": "VARCHAR DEFAULT 'joblib'",
                "training_history_json": "JSON",
                "onnx_storage_key": "VARCHAR",
                "optuna_params_json": "JSON",
                "params_json": "JSON",
                "decision_threshold": "FLOAT",
                "label_map_json": "JSON",
            })
            await _ensure_sqlite_columns(conn, "training_runs", {
                "error_message": "TEXT",
                "duration_ms": "FLOAT DEFAULT 0.0",
                "cache_key": "VARCHAR",
                "cache_hit": "BOOLEAN DEFAULT 0",
                "params_json": "JSON",
                "env_snapshot_json": "JSON",
                "config_json": "JSON",
            })
            await _ensure_sqlite_columns(conn, "deployments", {
                "stage": "VARCHAR DEFAULT 'production'",
                "model_version_id": "VARCHAR",
                "feature_view_id": "VARCHAR",
                "entity_key_column": "VARCHAR",
            })
            await _ensure_sqlite_columns(conn, "llm_request_logs", {
                "project_tag": "VARCHAR",
            })
