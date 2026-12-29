"""
AutoSage Core Engine — FastAPI Application Entry Point
Registers all routers, configures CORS, initializes DB/buckets, and manages worker/scheduler lifecycle.
"""

import asyncio
import logging
import pathlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import database
from config import get_app_version, settings
from database import create_tables
from storage import StorageBackendError, ensure_buckets_exist
from routers import (
    alerts,
    auth,
    bi,
    billing,
    connectors,
    datasets,
    export,
    feature_store,
    federation,
    governance,
    inference,
    lineage,
    llm_ops,
    projects,
    scheduler,
    sdk,
    training,
    vision,
)
from services import quota_service, scheduler_service
from services.http_safety import CredentialRedactingFilter, get_request_id, redact_sensitive_text
from services.security_middleware import SecurityHardeningMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
for _h in logging.getLogger().handlers:
    _h.addFilter(CredentialRedactingFilter())
logger = logging.getLogger("autosage.core")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context — runs setup on startup and tears down cleanly."""
    logger.info("AutoSage Core Engine starting up...")
    if (settings.ENV or "").strip().lower() != "test":
        settings.validate_network_security()
    settings.validate_production_security()

    try:
        await create_tables()
        async with database.AsyncSessionLocal() as db:
            await quota_service.ensure_default_plans(db)
            await db.commit()
        logger.info("Database tables and default SaaS plans initialized.")
    except Exception as e:
        logger.exception("Database setup failed during startup")
        raise RuntimeError(f"Database setup failed during startup: {e}") from e

    try:
        await asyncio.to_thread(ensure_buckets_exist)
        logger.info("Storage buckets ready.")
    except StorageBackendError as e:
        logger.error(f"Strict object storage initialization failed: {e}")
        raise
    except Exception as e:
        logger.warning(f"Storage setup warning (MinIO may not be running): {e}")

    stop_scheduler = asyncio.Event()
    scheduler_task = None
    is_redis_worker = (settings.WORKER_MODE or "").strip().lower() == "redis"
    if settings.ENABLE_SCHEDULER and not settings.is_test and not is_redis_worker:
        scheduler_task = asyncio.create_task(scheduler_service.scheduler_background_loop(stop_scheduler, interval_seconds=60))

    logger.info(f"AutoSage Core Engine running — ENV: {settings.ENV}")
    if settings.docs_enabled:
        logger.info(f"API docs: http://{settings.HOST}:{settings.PORT}/docs")

    yield

    stop_scheduler.set()
    if scheduler_task is not None:
        scheduler_task.cancel()
        try:
            await scheduler_task
        except asyncio.CancelledError:
            pass

    await training.wait_for_active_jobs()
    logger.info("AutoSage Core Engine shutting down.")


APP_VERSION = get_app_version()


app = FastAPI(
    title="AutoSage Core Engine",
    description=(
        "Multi-tenant Enterprise Data Intelligence, AutoML, Deep Learning, "
        "Computer Vision, Model Governance & LLM Ops backend for AutoSage Data."
    ),
    version=APP_VERSION,
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
    openapi_url="/openapi.json" if settings.docs_enabled else None,
    lifespan=lifespan,
)


@app.exception_handler(StorageBackendError)
async def handle_storage_backend_error(_request, exc: StorageBackendError):
    logger.error("[req=%s] Controlled storage failure: %s", get_request_id(), redact_sensitive_text(str(exc)))
    return JSONResponse(status_code=503, content={"detail": "Object storage service unavailable"})


@app.exception_handler(Exception)
async def handle_unexpected_error(_request, exc: Exception):
    req_id = get_request_id()
    logger.error("[req=%s] Unhandled internal error (%s): %s", req_id, exc.__class__.__name__, redact_sensitive_text(str(exc)))
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error (reference: {req_id})" if req_id else "Internal server error"},
        headers={"X-Request-ID": req_id} if req_id else None,
    )

app.add_middleware(SecurityHardeningMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(auth.router)
app.include_router(billing.router)
app.include_router(projects.router)
app.include_router(datasets.router)
app.include_router(connectors.router)
app.include_router(training.router)
app.include_router(inference.router)
app.include_router(export.router)
app.include_router(governance.router)
app.include_router(bi.router)
app.include_router(vision.router)
app.include_router(sdk.router)
app.include_router(lineage.router)
app.include_router(scheduler.router)
app.include_router(llm_ops.router)
app.include_router(alerts.router)
app.include_router(federation.router)
app.include_router(feature_store.router)


@app.get("/health", tags=["Health"])
async def health_check():
    """Lightweight liveness probe for load balancers and CI/CD pipelines."""
    return {
        "status": "ok",
        "service": "autosage-core-engine",
        "version": APP_VERSION,
        "environment": settings.ENV,
        "worker_mode": settings.WORKER_MODE,
    }


def mount_static_ui(target_app: FastAPI, ui_dir: str | pathlib.Path | None) -> bool:
    """Mount an exported Next.js static UI directory onto a FastAPI app if present."""
    raw = str(ui_dir).strip() if ui_dir is not None else ""
    if not raw:
        return False
    static_dir = pathlib.Path(raw).resolve()
    index_file = static_dir / "index.html"
    if not index_file.is_file():
        return False

    next_dir = static_dir / "_next"
    if next_dir.is_dir():
        target_app.mount("/_next", StaticFiles(directory=str(next_dir)), name="next_static")

    @target_app.get("/", include_in_schema=False)
    async def serve_spa_index():
        return FileResponse(index_file)

    @target_app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str):
        clean = (full_path or "").lstrip("/")
        if clean.startswith("api/") or clean in ("api", "docs", "redoc", "openapi.json", "health"):
            raise HTTPException(status_code=404, detail="Not found")
        if clean:
            candidate = (static_dir / clean).resolve()
            if candidate.is_relative_to(static_dir) and candidate.is_file():
                return FileResponse(candidate)
            html_candidate = (static_dir / f"{clean}.html").resolve()
            if html_candidate.is_relative_to(static_dir) and html_candidate.is_file():
                return FileResponse(html_candidate)
            dir_index = (static_dir / clean / "index.html").resolve()
            if dir_index.is_relative_to(static_dir) and dir_index.is_file():
                return FileResponse(dir_index)
        return FileResponse(index_file)

    return True


if not mount_static_ui(app, settings.STATIC_UI_DIR):
    @app.get("/", tags=["Root"])
    async def root():
        payload = {
            "message": "AutoSage Core Engine API",
            "health": "/health",
        }
        if settings.docs_enabled:
            payload["docs"] = "/docs"
        return payload
