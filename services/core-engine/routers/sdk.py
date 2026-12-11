"""
AutoSage Core Engine — Developer SDK Tracking Router
Allows external Python scripts (via `autosage` SDK) to track custom Scikit-Learn,
PyTorch, and Computer Vision runs, log epoch curves, upload model binaries, and auto-register versions.
"""

import uuid
from typing import Dict, Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import (
    ModelArtifact,
    ModelVersion,
    Project,
    RegisteredModel,
    TrainingRun,
    utc_now,
)
from schemas import SDKRunCreateRequest, SDKRunUpdateRequest
from services import governance_service
import storage as s3

router = APIRouter(prefix="/api/v1/sdk", tags=["Developer SDK"])


def _extract_primary_score(metrics: Dict[str, float]) -> float:
    for key in ("accuracy", "f1", "r2", "roc_auc", "silhouette", "val_metric"):
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    for v in metrics.values():
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


@router.post("/runs", response_model=dict)
async def create_sdk_run(request: SDKRunCreateRequest, db: AsyncSession = Depends(get_db)):
    """Start an SDK-tracked experiment run."""
    project = await db.get(Project, request.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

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
        created_at=now_ts,
    )
    db.add_all([run, artifact])
    governance_service.record_audit_log(
        db,
        request.project_id,
        "training_run",
        run_id,
        "sdk_run_started",
        actor="sdk",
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
    db: AsyncSession = Depends(get_db),
):
    """Log metrics, epoch curves, completion status, and optional Model Registry registration."""
    run = await db.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="SDK training run not found")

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
            params_json=request.params or {},
            model_card_json=governance_service.build_model_card(artifact, run, reg_name),
            is_approved=False,
            created_at=utc_now(),
        )
        db.add(mv)
        governance_service.record_audit_log(
            db,
            run.project_id,
            "model_version",
            mv.id,
            "sdk_run_logged",
            actor="sdk",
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
        "registered_version": registered_version_info,
    }


@router.post("/runs/{run_id}/artifact", response_model=dict)
async def upload_sdk_artifact(
    run_id: str,
    file: UploadFile = File(...),
    artifact_format: str = Form(default="joblib"),
    db: AsyncSession = Depends(get_db),
):
    """Upload a trained serialized model artifact (.joblib, .pt, .onnx, .json) for an SDK run."""
    run = await db.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="SDK training run not found")

    arts_res = await db.execute(select(ModelArtifact).where(ModelArtifact.training_run_id == run_id))
    artifact = arts_res.scalars().first()
    if not artifact:
        raise HTTPException(status_code=404, detail="Associated artifact record missing")

    raw_bytes = await file.read()
    filename = file.filename or f"model.{artifact_format}"
    storage_key = f"projects/{run.project_id}/models/{run_id}/{artifact.id}_{filename}"

    import asyncio
    await asyncio.to_thread(
        s3.upload_file,
        raw_bytes,
        settings.S3_BUCKET_MODELS,
        storage_key,
        "application/octet-stream",
    )

    artifact.storage_key = storage_key
    artifact.artifact_format = artifact_format
    await db.flush()

    return {
        "run_id": run.id,
        "artifact_id": artifact.id,
        "storage_key": storage_key,
        "artifact_format": artifact_format,
        "size_bytes": len(raw_bytes),
    }
