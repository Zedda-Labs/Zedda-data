"""
AutoSage Core Engine — Database Layer
Uses SQLAlchemy 2.0 async with PostgreSQL (production) or SQLite (local dev).
"""

from typing import AsyncGenerator
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import StaticPool
from config import settings

# SQLite needs special pool settings to avoid "database is locked" errors
_is_sqlite = settings.DATABASE_URL.startswith("sqlite")

_engine_kwargs = {
    "echo": settings.is_development,
    "pool_pre_ping": True,
}

if _is_sqlite:
    # SQLite can only handle one writer at a time — use StaticPool to reuse the same connection
    _engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    _engine_kwargs["poolclass"] = StaticPool

# Create async engine
engine = create_async_engine(
    settings.DATABASE_URL,
    **_engine_kwargs,
)

if _is_sqlite:
    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

# Session factory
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
    Usage:
        @router.get("/example")
        async def example(db: AsyncSession = Depends(get_db)):
            ...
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


async def create_tables():
    """Create all tables on startup and ensure additive dev SQLite columns exist."""
    from sqlalchemy import text
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if _is_sqlite:
            res = await conn.execute(text("PRAGMA table_info(model_artifacts)"))
            existing_cols = {row[1] for row in res.fetchall()}
            if "target_classes_json" not in existing_cols:
                await conn.execute(text("ALTER TABLE model_artifacts ADD COLUMN target_classes_json JSON"))
            if "explainability_json" not in existing_cols:
                await conn.execute(text("ALTER TABLE model_artifacts ADD COLUMN explainability_json JSON"))
            tr_res = await conn.execute(text("PRAGMA table_info(training_runs)"))
            tr_cols = {row[1] for row in tr_res.fetchall()}
            if "error_message" not in tr_cols:
                await conn.execute(text("ALTER TABLE training_runs ADD COLUMN error_message TEXT"))
