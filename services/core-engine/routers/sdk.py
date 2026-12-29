"""
AutoSage Core Engine — Developer SDK Tracking Router
Allows external Python scripts (via `autosage` SDK) to track custom Scikit-Learn,
PyTorch, and Computer Vision runs, log epoch curves, upload model binaries, and auto-register versions.
"""

import asyncio
import hmac
import json
import uuid
from typing import Dict, Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import (
    Deployment,
    ModelArtifact,
    ModelVersion,
    Project,
    RegisteredModel,
    TrainingRun,
    User,
    utc_now,
)
from schemas import SDKRunCreateRequest, SDKRunUpdateRequest
from services import auth_service, governance_service, quota_service
import storage as s3

router = APIRouter(prefix="/api/v1/sdk", tags=["Developer SDK"])

ALLOWED_SDK_ARTIFACT_FORMATS = frozenset({"onnx", "safetensors", "json"})
MAX_SDK_ARTIFACT_BYTES = 100 * 1024 * 1024  # 100 MB
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _extract_raw_bearer_or_key(request: Request) -> str:
    auth_header = request.headers.get("Authorization") or ""
    if auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return (request.headers.get("X-API-Key") or "").strip()


async def _authorize_sdk_caller(request: Request, db: AsyncSession) -> tuple[Optional[User], Optional[Deployment]]:
    user, token_dep = await auth_service.resolve_deployment_or_user(request, db)
    if user is None and token_dep is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required for SDK endpoints (Bearer JWT, X-API-Key, or active deployment key)",
        )
    if token_dep is not None:
        raw_token = _extract_raw_bearer_or_key(request)
        if not raw_token or not hmac.compare_digest(token_dep.api_key or "", raw_token):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid deployment API key")
        if token_dep.status != "active":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Deployment API key is not active")
    return user, token_dep


def _authorize_sdk_project_access(
    project: Optional[Project],
    user: Optional[User],
    token_dep: Optional[Deployment],
) -> str:
    if token_dep is not None:
        if project is None or token_dep.project_id != project.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: deployment key does not belong to this project",
            )
        return f"sdk:deployment:{token_dep.id}"

    auth_service.enforce_project_access(project, user, require_write=True)
    assert user is not None
    return user.email or user.id


def _extract_primary_score(metrics: Dict[str, float]) -> float:
    for key in ("accuracy", "f1", "r2", "roc_auc", "silhouette", "val_metric"):
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    for v in metrics.values():
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


@router.post("/runs", response_model=dict)
async def create_sdk_run(
    request: SDKRunCreateRequest,
    raw_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Start an SDK-tracked experiment run."""
    user, token_dep = await _authorize_sdk_caller(raw_request, db)
    project = await db.get(Project, request.project_id)
    actor = _authorize_sdk_project_access(project, user, token_dep)

    run_id = str(uuid.uuid4())
    artifact_id = str(uuid.uuid4())
    now_ts = utc_now()

    run = TrainingRun(
        id=run_id,
        project_id=request.project_id,
        dataset_id=None,
        problem_type=request.problem_type,
        target_column=request.target_column or "",
        feature_columns=request.feature_columns or [],
        test_size=0.2,
        cv_folds=2,
        status="running",
        params_json=dict(request.params or {}),
        started_at=now_ts,
    )
    artifact = ModelArtifact(
        id=artifact_id,
        training_run_id=run_id,
        name=request.name,
        algorithm=request.algorithm,
        problem_type=request.problem_type,
        framework=request.framework,
        artifact_format="custom",
        status="running",
        metrics_json={},
        params_json=dict(request.params or {}),
        created_at=now_ts,
    )
    db.add_all([run, artifact])
    governance_service.record_audit_log(
        db,
        request.project_id,
        "training_run",
        run_id,
        "sdk_run_started",
        actor=actor,
        details={"name": request.name, "framework": request.framework, "params": request.params},
    )
    project.updated_at = now_ts
    await db.flush()

    return {
        "run_id": run_id,
        "artifact_id": artifact_id,
        "project_id": request.project_id,
        "status": "running",
    }


@router.patch("/runs/{run_id}", response_model=dict)
async def update_sdk_run(
    run_id: str,
    request: SDKRunUpdateRequest,
    raw_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Log metrics, epoch curves, completion status, and optional Model Registry registration."""
    user, token_dep = await _authorize_sdk_caller(raw_request, db)
    run = await db.get(TrainingRun, run_id)
    if not run:
        if token_dep is not None:
            raise HTTPException(status_code=403, detail="Access denied")
        raise HTTPException(status_code=404, detail="SDK training run not found")
    project = await db.get(Project, run.project_id)
    actor = _authorize_sdk_project_access(project, user, token_dep)

    arts_res = await db.execute(select(ModelArtifact).where(ModelArtifact.training_run_id == run_id))
    artifact = arts_res.scalars().first()
    if not artifact:
        raise HTTPException(status_code=404, detail="Associated artifact record missing")

    if request.metrics is not None:
        merged_metrics = dict(artifact.metrics_json or {})
        merged_metrics.update(request.metrics)
        artifact.metrics_json = merged_metrics
        primary_val = _extract_primary_score(merged_metrics)
        artifact.test_score = primary_val
        artifact.cv_score = primary_val

    if request.params is not None:
        merged_run_params = dict(run.params_json or {})
        merged_run_params.update(request.params)
        run.params_json = merged_run_params
        merged_art_params = dict(artifact.params_json or {})
        merged_art_params.update(request.params)
        artifact.params_json = merged_art_params

    if request.training_history is not None:
        artifact.training_history_json = request.training_history

    if request.error_message is not None:
        run.error_message = request.error_message

    if request.status is not None:
        run.status = request.status
        artifact.status = "trained" if request.status == "completed" else request.status
        if request.status in ("completed", "failed"):
            run.completed_at = utc_now()
        if request.status == "completed":
            artifact.is_best = True
            run.best_model_id = artifact.id
            metric_key = governance_service.primary_metric_for_problem(run.problem_type)
            score_val = _extract_primary_score(artifact.metrics_json or {})
            run.leaderboard_json = [{"name": artifact.name, "score": score_val, "metric": metric_key}]

    registered_version_info: Optional[Dict[str, Any]] = None
    if request.register_model_name and run.status == "completed":
        target_stage = request.stage or "draft"
        if target_stage == "production":
            raise HTTPException(
                status_code=422,
                detail="Direct SDK registration to Production is forbidden; register as 'draft' or 'staging' and promote via Governance gates.",
            )
        reg_name = request.register_model_name.strip()
        rm_res = await db.execute(
            select(RegisteredModel)
            .where(RegisteredModel.project_id == run.project_id)
            .where(RegisteredModel.name == reg_name)
        )
        rm = rm_res.scalar_one_or_none()
        if not rm:
            rm = RegisteredModel(
                id=str(uuid.uuid4()),
                project_id=run.project_id,
                name=reg_name,
                model_type="sdk_custom",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            db.add(rm)
            await db.flush()

        max_v = (
            await db.execute(select(func.max(ModelVersion.version)).where(ModelVersion.registered_model_id == rm.id))
        ).scalar() or 0
        mv = ModelVersion(
            id=str(uuid.uuid4()),
            registered_model_id=rm.id,
            project_id=run.project_id,
            training_run_id=run.id,
            model_artifact_id=artifact.id,
            version=int(max_v) + 1,
            stage=target_stage,
            algorithm=artifact.algorithm,
            framework=artifact.framework or "custom",
            metrics_json=artifact.metrics_json or {},
            params_json=dict(artifact.params_json or request.params or {}),
            model_card_json=governance_service.build_model_card(artifact, run, reg_name),
            is_approved=False,
            registered_by=actor,
            created_at=utc_now(),
        )
        db.add(mv)
        governance_service.record_audit_log(
            db,
            run.project_id,
            "model_version",
            mv.id,
            "sdk_run_logged",
            actor=actor,
            to_stage=target_stage,
            details={"registeredModelName": reg_name, "version": mv.version, "metrics": artifact.metrics_json},
        )
        registered_version_info = {"versionId": mv.id, "version": mv.version, "stage": target_stage, "modelName": reg_name}

    project = await db.get(Project, run.project_id)
    if project:
        project.updated_at = utc_now()
    await db.flush()

    return {
        "run_id": run.id,
        "artifact_id": artifact.id,
        "status": run.status,
        "metrics": artifact.metrics_json or {},
        "params": run.params_json or {},
        "registered_version": registered_version_info,
    }


@router.post("/runs/{run_id}/artifact", response_model=dict)
async def upload_sdk_artifact(
    run_id: str,
    raw_request: Request,
    file: UploadFile = File(...),
    artifact_format: str = Form(default="onnx"),
    db: AsyncSession = Depends(get_db),
):
    """Upload a safe external model artifact (.onnx, .safetensors, .json) for an SDK run."""
    user, token_dep = await _authorize_sdk_caller(raw_request, db)
    run = await db.get(TrainingRun, run_id)
    if not run:
        if token_dep is not None:
            raise HTTPException(status_code=403, detail="Access denied")
        raise HTTPException(status_code=404, detail="SDK training run not found")
    project = await db.get(Project, run.project_id)
    _authorize_sdk_project_access(project, user, token_dep)

    fmt = (artifact_format or "").strip().lower().lstrip(".")
    if fmt not in ALLOWED_SDK_ARTIFACT_FORMATS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported or unsafe external artifact_format '{artifact_format}'. "
                f"Allowed formats: {sorted(ALLOWED_SDK_ARTIFACT_FORMATS)}"
            ),
        )

    arts_res = await db.execute(select(ModelArtifact).where(ModelArtifact.training_run_id == run_id))
    artifact = arts_res.scalars().first()
    if not artifact:
        raise HTTPException(status_code=404, detail="Associated artifact record missing")

    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_SDK_ARTIFACT_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Artifact exceeds maximum allowed size ({MAX_SDK_ARTIFACT_BYTES // (1024 * 1024)} MB)",
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded artifact file is empty")

    if fmt == "json":
        try:
            json.loads(raw_bytes.decode("utf-8"))
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Invalid JSON artifact payload: {e}")

    await quota_service.enforce_quota(
        db,
        project.org_id if project else None,
        "csv_size",
        file_size_bytes=len(raw_bytes),
    )

    # Always generate storage key server-side; never trust client-supplied filename.
    storage_key = f"projects/{run.project_id}/models/{run_id}/{artifact.id}.{fmt}"

    await asyncio.to_thread(
        s3.upload_file,
        raw_bytes,
        settings.S3_BUCKET_MODELS,
        storage_key,
        "application/octet-stream",
    )

    artifact.storage_key = storage_key
    if fmt == "onnx":
        artifact.onnx_storage_key = storage_key
    artifact.artifact_format = fmt
    await db.flush()

    return {
        "run_id": run.id,
        "artifact_id": artifact.id,
        "storage_key": storage_key,
        "artifact_format": fmt,
        "size_bytes": len(raw_bytes),
    }
