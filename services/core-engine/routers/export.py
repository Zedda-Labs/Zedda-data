"""
AutoSage Core Engine — Export Router (Tasks 4.0 & 4.1)
Generates standalone Python scripts AND ONNX runtime model bundles.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Query, Request
from fastapi.responses import PlainTextResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from config import settings
from database import get_db
from models.orm_models import Project, Dataset, TrainingRun, ModelArtifact, User
from services.code_export_service import generate_python_script, sanitize_export_slug
from services import auth_service
from services.http_safety import build_content_disposition, redact_sensitive_text, safe_internal_error_detail
import storage as s3

router = APIRouter(prefix="/api/v1/export", tags=["Export"])


@router.get("/projects/{project_id}/python", response_class=PlainTextResponse)
async def export_python_script(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Export a complete, standalone Python script for the best trained model pipeline.
    The script can be run in any Python environment or Jupyter Notebook.
    """
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    runs_result = await db.execute(
        select(TrainingRun)
        .where(TrainingRun.project_id == project_id)
        .where(TrainingRun.status == "completed")
        .order_by(TrainingRun.completed_at.desc())
    )
    run = runs_result.scalars().first()
    if not run:
        raise HTTPException(status_code=404, detail="No completed training run found. Train a model first.")

    if not run.best_model_id:
        raise HTTPException(status_code=404, detail="No best model identified in this training run.")

    best_model = await db.get(ModelArtifact, run.best_model_id)
    if not best_model:
        raise HTTPException(status_code=404, detail="Best model artifact not found.")

    raw_dataset_result = await db.execute(
        select(Dataset)
        .where(Dataset.project_id == project_id)
        .where(Dataset.stage == "raw")
        .order_by(Dataset.created_at.asc())
    )
    raw_dataset = raw_dataset_result.scalars().first()

    clean_dataset_result = await db.execute(
        select(Dataset)
        .where(Dataset.project_id == project_id)
        .where(Dataset.stage.in_(["clean", "features"]))
        .order_by(Dataset.created_at.desc())
    )
    processed_datasets = clean_dataset_result.scalars().all()
    latest_processed = processed_datasets[0] if processed_datasets else None

    cleaning_steps = []
    feature_steps = []
    if latest_processed and latest_processed.cleaning_log_json:
        cleaning_steps = latest_processed.cleaning_log_json.get("steps", [])
        feature_steps = latest_processed.cleaning_log_json.get("feature_steps", [])

    profile_source = latest_processed if (latest_processed and latest_processed.profile_json) else raw_dataset
    numeric_cols = []
    categorical_cols = []
    if profile_source and profile_source.profile_json:
        profile = profile_source.profile_json
        for col in profile.get("columns", []):
            if col.get("name") in (run.feature_columns or []):
                if col.get("type") in ("integer", "float"):
                    numeric_cols.append(col["name"])
                elif col.get("type") in ("categorical", "text", "boolean"):
                    categorical_cols.append(col["name"])

    script = await asyncio.to_thread(
        generate_python_script,
        project_name=project.name,
        filename=raw_dataset.original_filename if raw_dataset else "dataset.csv",
        file_format=raw_dataset.format if raw_dataset else "csv",
        cleaning_steps=cleaning_steps,
        feature_steps=feature_steps,
        target_column=run.target_column or "",
        feature_columns=run.feature_columns or [],
        problem_type=run.problem_type,
        best_model_name=best_model.name,
        best_model_metrics=best_model.metrics_json or {},
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )

    disp = build_content_disposition(
        f"autosage_pipeline_{sanitize_export_slug(project.name, fallback='project')}",
        ext="py",
        fallback="autosage_pipeline",
    )
    return PlainTextResponse(
        content=script,
        media_type="text/plain",
        headers={"Content-Disposition": disp},
    )


@router.get("/models/{artifact_id}/onnx")
async def export_model_onnx(
    artifact_id: str,
    request: Request,
    bundle: bool = Query(default=False, description="When true, returns a .zip bundle with model.onnx + metadata.json"),
    db: AsyncSession = Depends(get_db),
):
    """Export a trained tabular or Vision model artifact to ONNX Runtime format (.onnx or .zip bundle)."""
    user, token_dep = await auth_service.resolve_deployment_or_user(request, db)
    artifact = await db.get(ModelArtifact, artifact_id)
    if not artifact or not artifact.storage_key:
        raise HTTPException(status_code=404, detail="Model artifact not found or has no serialized weights")
    run = await db.get(TrainingRun, artifact.training_run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Parent training run not found")
    project = await db.get(Project, run.project_id)
    if token_dep is not None:
        if token_dep.project_id != run.project_id:
            raise HTTPException(status_code=403, detail="Deployment API key cannot access this artifact")
    else:
        auth_service.enforce_project_access(project, user, require_write=False)

    from services import onnx_service

    # Check cached ONNX bytes first
    onnx_bytes: Optional[bytes] = None
    if artifact.onnx_storage_key:
        try:
            onnx_bytes = await asyncio.to_thread(s3.download_file, settings.S3_BUCKET_MODELS, artifact.onnx_storage_key)
        except Exception:
            onnx_bytes = None

    if onnx_bytes is None:
        from services import artifact_security

        try:
            if artifact.artifact_format == "torch_state" or artifact.problem_type == "vision":
                from services import cv_service

                artifact_security.assert_trusted_vision_artifact(artifact, run=run)
                raw_model_bytes = await asyncio.to_thread(s3.download_file, settings.S3_BUCKET_MODELS, artifact.storage_key)
                loaded = await asyncio.to_thread(cv_service.load_vision_checkpoint, raw_model_bytes)
                onnx_bytes = await asyncio.to_thread(onnx_service.export_vision_model_to_onnx, loaded)
            else:
                from services import ml_service

                artifact_security.assert_trusted_tabular_artifact(artifact, run=run)
                raw_model_bytes = await asyncio.to_thread(s3.download_file, settings.S3_BUCKET_MODELS, artifact.storage_key)
                pipeline = await asyncio.to_thread(ml_service.deserialize_pipeline, raw_model_bytes)
                onnx_bytes = await asyncio.to_thread(
                    onnx_service.export_sklearn_or_pytorch_tabular_to_onnx,
                    pipeline,
                    run.feature_columns or [],
                )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=redact_sensitive_text(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=safe_internal_error_detail("ONNX export failed", e))

        onnx_key = f"projects/{run.project_id}/models/{run.id}/{artifact.id}.onnx"
        await asyncio.to_thread(s3.upload_file, onnx_bytes, settings.S3_BUCKET_MODELS, onnx_key)
        artifact.onnx_storage_key = onnx_key
        await db.flush()

    safe_name = sanitize_export_slug(artifact.algorithm, fallback="model")
    if bundle:
        metadata = {
            "artifact_id": artifact.id,
            "algorithm": artifact.algorithm,
            "framework": artifact.framework,
            "problem_type": artifact.problem_type,
            "feature_columns": run.feature_columns or [],
            "target_column": run.target_column,
            "target_classes": artifact.target_classes_json,
            "metrics": artifact.metrics_json or {},
        }
        zip_bytes = await asyncio.to_thread(onnx_service.build_onnx_bundle_zip, onnx_bytes, metadata)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": build_content_disposition(f"{safe_name}_onnx_bundle", ext="zip", fallback="model_onnx_bundle")},
        )

    return Response(
        content=onnx_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": build_content_disposition(safe_name, ext="onnx", fallback="model")},
    )
