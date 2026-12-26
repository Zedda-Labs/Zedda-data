"""
AutoSage Core Engine — Projects Router
Handles project CRUD and full state hydration from the database.
"""

import json
import uuid
import asyncio
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database import get_db
from models.orm_models import (
    Project,
    Dataset,
    TrainingRun,
    ModelArtifact,
    Deployment,
    PredictionLog,
    DriftReport,
    RegisteredModel,
    ModelVersion,
    GovernanceAuditLog,
    PredictionFeedback,
    BIDashboard,
    OnlineFeatureView,
    utc_now,
)
from services import auth_service, feature_store_service, governance_service
from schemas import ProjectCreateRequest, ProjectUpdateRequest, ProjectResponse
from models.orm_models import User
from config import settings
import storage as s3

router = APIRouter(prefix="/api/v1/projects", tags=["Projects"])


def build_curl_example(
    endpoint_path: str,
    api_key: str,
    feature_columns: Optional[List[str]] = None,
) -> str:
    """Build a valid JSON cURL command for a deployment."""
    base_url = settings.PUBLIC_API_URL.rstrip("/")
    cols = (feature_columns or [])[:3] or ["feature1", "feature2"]
    payload = json.dumps({"features": {col: 0 for col in cols}})
    return (
        f"curl -X POST {base_url}{endpoint_path} \\\n"
        f'  -H "Authorization: Bearer {api_key}" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f"  -d '{payload}'"
    )


@router.get("", response_model=List[ProjectResponse])
async def list_projects(
    user: Optional[auth_service.AuthContext] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """List all projects ordered by most recently updated, isolated by organization."""
    stmt = select(Project)
    if user is not None:
        if user.org_id is not None:
            stmt = stmt.where(Project.org_id == user.org_id)
        else:
            stmt = stmt.where(Project.org_id.is_(None)).where(Project.owner_id == user.id)
    else:
        if settings.is_production or settings.REQUIRE_AUTH:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
        stmt = stmt.where(Project.org_id.is_(None))
    result = await db.execute(stmt.order_by(Project.updated_at.desc()))
    return result.scalars().all()


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    request: ProjectCreateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new project in the database."""
    if user is not None and (user.role or "viewer") == "viewer":
        raise HTTPException(status_code=403, detail="Viewer role cannot create projects")

    project_id = (request.id or "").strip() or str(uuid.uuid4())
    existing = await db.get(Project, project_id)
    if existing:
        raise HTTPException(status_code=409, detail=f"Project '{project_id}' already exists")

    now_ts = utc_now()
    project = Project(
        id=project_id,
        name=request.name.strip(),
        description=request.description,
        current_stage="source",
        owner_id=user.id if user else None,
        org_id=user.org_id if user else None,
        created_at=now_ts,
        updated_at=now_ts,
    )
    db.add(project)
    await db.flush()
    return project


@router.get("/{project_id}", response_model=dict)
async def get_project_detail(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return a project with all hydrated datasets, runs, models, deployments, drift reports, and logs."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    ds_result = await db.execute(
        select(Dataset).where(Dataset.project_id == project_id).order_by(Dataset.created_at.asc())
    )
    datasets = ds_result.scalars().all()

    runs_result = await db.execute(
        select(TrainingRun).where(TrainingRun.project_id == project_id).order_by(TrainingRun.started_at.desc())
    )
    runs = runs_result.scalars().all()

    hydrated_runs = []
    for run in runs:
        models_result = await db.execute(
            select(ModelArtifact).where(ModelArtifact.training_run_id == run.id)
        )
        artifacts = models_result.scalars().all()
        hydrated_runs.append({
            "id": run.id,
            "projectId": run.project_id,
            "datasetId": run.dataset_id,
            "problemType": run.problem_type,
            "targetColumn": run.target_column,
            "featureColumns": run.feature_columns or [],
            "testSize": run.test_size,
            "cvFolds": run.cv_folds,
            "status": run.status,
            "error": run.error_message,
            "bestModelId": run.best_model_id,
            "durationMs": run.duration_ms or 0.0,
            "cacheHit": bool(run.cache_hit),
            "cacheKey": run.cache_key,
            "params": run.params_json or {},
            "envSnapshot": run.env_snapshot_json or {},
            "mlflowRunId": run.mlflow_run_id,
            "leaderboard": run.leaderboard_json or [],
            "startedAt": run.started_at.isoformat() if run.started_at else None,
            "completedAt": run.completed_at.isoformat() if run.completed_at else None,
            "models": [
                {
                    "id": a.id,
                    "name": a.name,
                    "algorithm": a.algorithm,
                    "problemType": a.problem_type,
                    "status": a.status,
                    "framework": a.framework or "sklearn",
                    "metrics": a.metrics_json or {},
                    "cvScore": a.cv_score,
                    "cvStd": a.cv_std,
                    "trainScore": a.train_score,
                    "testScore": a.test_score,
                    "fitTimeMs": a.fit_time_ms,
                    "isBest": a.is_best,
                    "isOverfit": a.is_overfit,
                    "trainingHistory": a.training_history_json,
                    "optunaParams": a.optuna_params_json,
                    "params": a.params_json or {},
                    "decisionThreshold": a.decision_threshold,
                    "labelMap": a.label_map_json,
                    "mlflowRunId": a.mlflow_run_id,
                    "explainability": a.explainability_json,
                }
                for a in artifacts
            ],
        })

    deps_result = await db.execute(
        select(Deployment).where(Deployment.project_id == project_id).order_by(Deployment.created_at.desc())
    )
    deps = deps_result.scalars().all()
    dep_ids = [d.id for d in deps]

    drift_reports = []
    prediction_logs = []
    if dep_ids:
        drift_result = await db.execute(
            select(DriftReport).where(DriftReport.deployment_id.in_(dep_ids)).order_by(DriftReport.created_at.desc())
        )
        for rep in drift_result.scalars().all():
            raw_psi = rep.feature_psi_json or {}
            if isinstance(raw_psi, dict) and "scores" in raw_psi:
                scores = raw_psi.get("scores", {})
                details = raw_psi.get("details", [])
                pred_drift = raw_psi.get("predictionDrift", {})
                base_rows = raw_psi.get("baselineRowCount", 0)
                curr_rows = raw_psi.get("currentRowCount", 0)
            else:
                scores = raw_psi if isinstance(raw_psi, dict) else {}
                details = []
                pred_drift = {}
                base_rows = 0
                curr_rows = 0

            drift_reports.append({
                "id": rep.id,
                "deploymentId": rep.deployment_id,
                "overallDriftScore": rep.overall_drift_score,
                "driftLevel": rep.drift_level,
                "featurePsi": scores,
                "featureDetails": details,
                "predictionDrift": pred_drift,
                "baselineRowCount": base_rows,
                "currentRowCount": curr_rows,
                "recommendation": rep.recommendation,
                "createdAt": rep.created_at.isoformat() if rep.created_at else None,
            })

        pred_result = await db.execute(
            select(PredictionLog)
            .where(PredictionLog.deployment_id.in_(dep_ids))
            .order_by(PredictionLog.created_at.desc())
            .limit(200)
        )
        for plog in pred_result.scalars().all():
            prediction_logs.append({
                "id": plog.id,
                "deploymentId": plog.deployment_id,
                "input": plog.input_json,
                "output": plog.output_json,
                "latencyMs": plog.latency_ms,
                "createdAt": plog.created_at.isoformat() if plog.created_at else None,
            })

    rm_result = await db.execute(
        select(RegisteredModel).where(RegisteredModel.project_id == project_id).order_by(RegisteredModel.updated_at.desc())
    )
    reg_models = rm_result.scalars().all()
    hydrated_registered_models = []
    for rm in reg_models:
        mv_res = await db.execute(
            select(ModelVersion).where(ModelVersion.registered_model_id == rm.id).order_by(ModelVersion.version.desc())
        )
        hydrated_registered_models.append(
            governance_service.serialize_registered_model(rm, mv_res.scalars().all())
        )

    audit_result = await db.execute(
        select(GovernanceAuditLog)
        .where(GovernanceAuditLog.project_id == project_id)
        .order_by(GovernanceAuditLog.created_at.desc())
        .limit(200)
    )
    hydrated_audit_logs = [governance_service.serialize_audit_log(a) for a in audit_result.scalars().all()]

    bi_result = await db.execute(
        select(BIDashboard).where(BIDashboard.project_id == project_id).order_by(BIDashboard.updated_at.desc())
    )
    hydrated_dashboards = [
        {
            "id": b.id,
            "projectId": b.project_id,
            "name": b.name,
            "description": b.description,
            "layout": b.layout_json,
            "updatedAt": b.updated_at.isoformat() if b.updated_at else None,
        }
        for b in bi_result.scalars().all()
    ]

    feedback_items = []
    if dep_ids:
        fb_res = await db.execute(
            select(PredictionFeedback)
            .where(PredictionFeedback.deployment_id.in_(dep_ids))
            .order_by(PredictionFeedback.created_at.desc())
            .limit(200)
        )
        for fb in fb_res.scalars().all():
            feedback_items.append({
                "id": fb.id,
                "deploymentId": fb.deployment_id,
                "predictionLogId": fb.prediction_log_id,
                "actualValue": (fb.actual_json or {}).get("value"),
                "isCorrect": fb.is_correct,
                "source": fb.source,
                "createdAt": fb.created_at.isoformat() if fb.created_at else None,
            })

    return {
        "project": {
            "id": project.id,
            "name": project.name,
            "description": project.description,
            "current_stage": project.current_stage,
            "created_at": project.created_at.isoformat() if project.created_at else None,
            "updated_at": project.updated_at.isoformat() if project.updated_at else None,
        },
        "datasets": [
            {
                "id": d.id,
                "project_id": d.project_id,
                "name": d.name,
                "original_filename": d.original_filename,
                "format": d.format,
                "stage": d.stage,
                "modality": d.modality or "tabular",
                "parent_dataset_id": d.parent_dataset_id,
                "duration_ms": d.duration_ms or 0.0,
                "cache_key": d.cache_key,
                "metadata": d.metadata_json,
                "file_size_bytes": d.file_size_bytes,
                "row_count": d.row_count,
                "col_count": d.col_count,
                "profile": d.profile_json,
                "cleaning_log": d.cleaning_log_json,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in datasets
        ],
        "training_runs": hydrated_runs,
        "deployments": [
            {
                "id": d.id,
                "project_id": d.project_id,
                "model_artifact_id": d.model_artifact_id,
                "version": d.version,
                "stage": d.stage or "production",
                "model_version_id": d.model_version_id,
                "status": d.status,
                "api_key": d.api_key,
                "endpoint_path": d.endpoint_path,
                "feature_columns": d.feature_columns or [],
                "target_column": d.target_column,
                "problem_type": d.problem_type,
                "total_predictions": d.total_predictions or 0,
                "avg_latency_ms": d.avg_latency_ms or 0.0,
                "feature_view_id": d.feature_view_id,
                "entity_key_column": d.entity_key_column,
                "created_at": d.created_at.isoformat() if d.created_at else None,
                "curl_example": build_curl_example(d.endpoint_path, d.api_key, d.feature_columns),
            }
            for d in deps
        ],
        "drift_reports": drift_reports,
        "prediction_logs": prediction_logs,
        "registered_models": hydrated_registered_models,
        "audit_logs": hydrated_audit_logs,
        "feedbacks": feedback_items,
        "bi_dashboards": hydrated_dashboards,
    }


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    request: ProjectUpdateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Update project metadata or current workflow stage."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    if request.name is not None:
        project.name = request.name.strip()
    if request.description is not None:
        project.description = request.description
    if request.current_stage is not None:
        project.current_stage = request.current_stage
    project.updated_at = utc_now()
    await db.flush()
    return project


@router.delete("/{project_id}", status_code=status.HTTP_200_OK)
async def delete_project(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a project along with all its datasets, runs, deployments, and stored artifacts."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    ds_result = await db.execute(select(Dataset).where(Dataset.project_id == project_id))
    datasets = ds_result.scalars().all()

    runs_result = await db.execute(select(TrainingRun).where(TrainingRun.project_id == project_id))
    runs = runs_result.scalars().all()
    run_ids = [r.id for r in runs]

    artifacts = []
    if run_ids:
        art_result = await db.execute(select(ModelArtifact).where(ModelArtifact.training_run_id.in_(run_ids)))
        artifacts = art_result.scalars().all()

    deps_result = await db.execute(select(Deployment).where(Deployment.project_id == project_id))
    deps = deps_result.scalars().all()
    dep_ids = [d.id for d in deps]

    from models.orm_models import (
        AlertChannel,
        RegisteredModel,
        ModelVersion,
        GovernanceAuditLog,
        PredictionFeedback,
        BIDashboard,
        StepExecutionCache,
        PipelineRun,
        PipelineStepRun,
        DataConnection,
        ScheduledJob,
    )

    # Collect object storage keys to clean up ONLY AFTER the DB commit succeeds (BE-01)
    blobs_to_delete: list[tuple[str, str]] = []
    for d in datasets:
        if d.storage_key:
            blobs_to_delete.append((settings.S3_BUCKET_DATASETS, d.storage_key))
    for a in artifacts:
        if a.storage_key:
            blobs_to_delete.append((settings.S3_BUCKET_MODELS, a.storage_key))
        if a.onnx_storage_key:
            blobs_to_delete.append((settings.S3_BUCKET_MODELS, a.onnx_storage_key))
    for r in runs:
        blobs_to_delete.append((settings.S3_BUCKET_MODELS, f"projects/{project_id}/models/{r.id}/eval_split.joblib"))

    if dep_ids:
        fb_result = await db.execute(select(PredictionFeedback).where(PredictionFeedback.deployment_id.in_(dep_ids)))
        for item in fb_result.scalars().all():
            await db.delete(item)
        pred_result = await db.execute(select(PredictionLog).where(PredictionLog.deployment_id.in_(dep_ids)))
        for item in pred_result.scalars().all():
            await db.delete(item)
        drift_result = await db.execute(select(DriftReport).where(DriftReport.deployment_id.in_(dep_ids)))
        for item in drift_result.scalars().all():
            await db.delete(item)

    mv_result = await db.execute(select(ModelVersion).where(ModelVersion.project_id == project_id))
    for item in mv_result.scalars().all():
        await db.delete(item)
    rm_result = await db.execute(select(RegisteredModel).where(RegisteredModel.project_id == project_id))
    for item in rm_result.scalars().all():
        await db.delete(item)
    audit_result = await db.execute(select(GovernanceAuditLog).where(GovernanceAuditLog.project_id == project_id))
    for item in audit_result.scalars().all():
        await db.delete(item)
    bi_result = await db.execute(select(BIDashboard).where(BIDashboard.project_id == project_id))
    for item in bi_result.scalars().all():
        await db.delete(item)
    sc_result = await db.execute(select(StepExecutionCache).where(StepExecutionCache.project_id == project_id))
    for item in sc_result.scalars().all():
        await db.delete(item)
    psr_result = await db.execute(select(PipelineStepRun).where(PipelineStepRun.project_id == project_id))
    for item in psr_result.scalars().all():
        await db.delete(item)
    conn_result = await db.execute(select(DataConnection).where(DataConnection.project_id == project_id))
    for item in conn_result.scalars().all():
        await db.delete(item)
    sched_result = await db.execute(select(ScheduledJob).where(ScheduledJob.project_id == project_id))
    for item in sched_result.scalars().all():
        await db.delete(item)
    alert_result = await db.execute(select(AlertChannel).where(AlertChannel.project_id == project_id))
    for item in alert_result.scalars().all():
        await db.delete(item)
    fv_result = await db.execute(select(OnlineFeatureView).where(OnlineFeatureView.project_id == project_id))
    fv_rows = fv_result.scalars().all()
    fv_ids = [fv.id for fv in fv_rows]
    for fv in fv_rows:
        await db.delete(fv)
    await db.flush()

    pr_result = await db.execute(select(PipelineRun).where(PipelineRun.project_id == project_id))
    for item in pr_result.scalars().all():
        await db.delete(item)
    await db.flush()

    # Flush child tiers in strict FK leaf-to-root order for SQLite PRAGMA foreign_keys=ON
    for dep in deps:
        await db.delete(dep)
    await db.flush()
    for art in artifacts:
        await db.delete(art)
    await db.flush()
    for run in runs:
        await db.delete(run)
    await db.flush()
    for ds in datasets:
        await db.delete(ds)
    await db.flush()

    await db.delete(project)
    await db.commit()

    # Clean up object storage / local disk blobs strictly AFTER durable DB commit
    for bucket, key in blobs_to_delete:
        try:
            await asyncio.to_thread(s3.delete_file, bucket, key)
        except Exception:
            pass

    for fid in fv_ids:
        await asyncio.to_thread(feature_store_service.purge_feature_view, fid)

    return {"deleted": True, "id": project_id}
