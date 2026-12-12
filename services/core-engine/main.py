"""
AutoSage Core Engine — FastAPI Application Entry Point
Registers all routers, configures CORS, and runs startup tasks.

Run locally:
    cd mini-services/core-engine
    pip install -r requirements.txt
    cp .env.example .env          # Fill in your values
    uvicorn main:app --reload --port 8000

The interactive API docs will be at: http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from database import create_tables
from storage import ensure_buckets_exist
from routers import projects, datasets, training, inference, export, governance, bi, vision, sdk, lineage

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("autosage.core")


# ============================================================
# LIFESPAN — Startup & Shutdown
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context — runs setup on startup.
    """
    logger.info("AutoSage Core Engine starting up...")

    # Create database tables (dev mode — use Alembic for production)
    try:
        await create_tables()
        logger.info("Database tables initialized.")
    except Exception as e:
        logger.warning(f"Database setup warning (may already exist): {e}")

    # Ensure S3/MinIO buckets exist
    try:
        import asyncio
        await asyncio.to_thread(ensure_buckets_exist)
        logger.info("Storage buckets ready.")
    except Exception as e:
        logger.warning(f"Storage setup warning (MinIO may not be running): {e}")

    logger.info(f"AutoSage Core Engine running — ENV: {settings.ENV}")
    logger.info(f"API docs: http://{settings.HOST}:{settings.PORT}/docs")

    yield

    await training.wait_for_active_jobs()
    logger.info("AutoSage Core Engine shutting down.")


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="AutoSage Core Engine",
    description=(
        "Production-grade data intelligence and AutoML backend for AutoSage. "
        "Provides REST APIs for dataset profiling, data cleaning, AutoML training, "
        "model deployment, and drift monitoring."
    ),
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ============================================================
# CORS — Allow Next.js frontend to call this API
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


# ============================================================
# ROUTERS
# ============================================================

app.include_router(projects.router)
app.include_router(datasets.router)
app.include_router(training.router)
app.include_router(inference.router)
app.include_router(export.router)
app.include_router(governance.router)
app.include_router(bi.router)
app.include_router(vision.router)
app.include_router(sdk.router)
app.include_router(lineage.router)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health", tags=["Health"])
async def health_check():
    """
    Lightweight liveness probe for load balancers and CI/CD pipelines.
    Returns 200 OK when the service is running.
    """
    return {
        "status": "ok",
        "service": "autosage-core-engine",
        "version": "0.2.0",
        "environment": settings.ENV,
    }


@app.get("/", tags=["Root"])
async def root():
    """API root — redirects to interactive docs."""
    return {
        "message": "AutoSage Core Engine API",
        "docs": "/docs",
        "health": "/health",
    }
