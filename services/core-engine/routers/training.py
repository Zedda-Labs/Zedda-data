"""
AutoSage Core Engine — Training Router
Handles AutoML training runs, experiment tracking, and model artifact storage.
"""

import uuid
import asyncio
from datetime import datetime
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database import get_db
from models.orm_models import Dataset, Project, TrainingRun, ModelArtifact, utc_now
from schemas import TrainingRequest, TrainingRunResponse, ModelResultResponse
from services import ml_service, explain_service
from config import settings
import storage as s3

router = APIRouter(prefix="/api/v1/training", tags=["Training"])


@router.post("/{project_id}/run", response_model=dict)
async def start_training_run(
    project_id: str,
    request: TrainingRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Start an AutoML training run across multiple algorithms.
    Uses sklearn Pipelines with zero data leakage — preprocessor fitted on X_train only.
    All runs are logged to MLflow with parameters, metrics, and serialized pipeline artifacts.
    """
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if request.problem_type != "clustering" and not request.target_column:
        raise HTTPException(status_code=422, detail="target_column is required for supervised learning")

    # Load the dataset
    dataset = await db.get(Dataset, request.dataset_id)
    if not dataset or dataset.project_id != project_id:
        raise HTTPException(status_code=404, detail="Dataset not found")

    # Load DataFrame from storage
    df_polars = await _load_df(dataset)
    df = df_polars.to_pandas()

    # Create training run record in DB (status: running)
    run_id = str(uuid.uuid4())
    run = TrainingRun(
        id=run_id,
        project_id=project_id,
        dataset_id=dataset.id,
        problem_type=request.problem_type,
        target_column=request.target_column,
        feature_columns=request.feature_columns,
        test_size=request.test_size,
        cv_folds=request.cv_folds,
        status="running",
        started_at=utc_now(),
    )
    db.add(run)
    await db.flush()

    # Run AutoML (this may take 10–60 seconds — runs in thread pool)
    try:
        result = await asyncio.to_thread(
            ml_service.run_automl,
            df,
            request.target_column,
            request.problem_type,
            request.test_size,
            request.cv_folds,
            request.feature_columns,
            project_id,
        )
    except Exception as e:
        run.status = "failed"
        await db.flush()
        raise HTTPException(status_code=500, detail=f"AutoML training failed: {str(e)}")

    # Persist evaluation split for real explainability computation
    eval_split_bytes = result.pop("evalSplitBytes", None)
    if eval_split_bytes:
        eval_split_key = f"projects/{project_id}/models/{run_id}/eval_split.joblib"
        try:
            await asyncio.to_thread(
                s3.upload_file,
                eval_split_bytes,
                settings.S3_BUCKET_MODELS,
                eval_split_key,
            )
        except Exception:
            pass

    target_classes = result.get("targetClasses")

    # Save model artifacts to storage and create ModelArtifact records
    model_records = []
    best_model_db_id = None

    for model_result in result["models"]:
        if model_result["status"] != "trained":
            continue

        artifact_id = model_result["id"]
        storage_key = None

        pipeline_bytes = model_result.pop("pipelineBytes", None)
        if pipeline_bytes:
            storage_key = f"projects/{project_id}/models/{run_id}/{artifact_id}.joblib"
            await asyncio.to_thread(
                s3.upload_file,
                pipeline_bytes,
                settings.S3_BUCKET_MODELS,
                storage_key,
            )

        artifact = ModelArtifact(
            id=artifact_id,
            training_run_id=run_id,
            name=model_result["name"],
            algorithm=model_result["algorithm"],
            problem_type=model_result["problemType"],
            status=model_result["status"],
            metrics_json=model_result["metrics"],
            cv_score=model_result["cvScore"],
            cv_std=model_result["cvStd"],
            train_score=model_result["trainScore"],
            test_score=model_result["testScore"],
            fit_time_ms=model_result["fitTimeMs"],
            is_best=model_result["isBest"],
            is_overfit=model_result["isOverfit"],
            storage_key=storage_key,
            target_classes_json=target_classes,
        )
        db.add(artifact)
        model_records.append(artifact)

        if model_result["isBest"]:
            best_model_db_id = artifact_id

    # Update training run record
    run.feature_columns = result["featureColumns"]
    run.status = "completed"
    run.completed_at = utc_now()
    run.leaderboard_json = result["leaderboard"]
    run.best_model_id = best_model_db_id
    project.updated_at = utc_now()
    await db.flush()

    # Return response
    model_responses = [
        ModelResultResponse(
            id=a.id,
            name=a.name,
            algorithm=a.algorithm,
            problem_type=a.problem_type,
            status=a.status,
            metrics=a.metrics_json or {},
            cv_score=a.cv_score,
            cv_std=a.cv_std,
            train_score=a.train_score,
            test_score=a.test_score,
            fit_time_ms=a.fit_time_ms,
            is_best=a.is_best,
            is_overfit=a.is_overfit,
        )
        for a in model_records
    ]

    return {
        "id": run_id,
        "projectId": project_id,
        "problemType": run.problem_type,
        "targetColumn": run.target_column,
        "featureColumns": result["featureColumns"],
        "status": "completed",
        "models": [m.model_dump() for m in model_responses],
        "leaderboard": result["leaderboard"],
        "startedAt": run.started_at.isoformat(),
        "completedAt": run.completed_at.isoformat(),
    }


@router.get("/{project_id}/runs")
async def list_training_runs(project_id: str, db: AsyncSession = Depends(get_db)):
    """List all training runs for a project."""
    result = await db.execute(
        select(TrainingRun).where(TrainingRun.project_id == project_id)
        .order_by(TrainingRun.started_at.desc())
    )
    runs = result.scalars().all()
    return [{"id": r.id, "status": r.status, "problemType": r.problem_type,
             "targetColumn": r.target_column, "startedAt": r.started_at.isoformat()} for r in runs]


@router.post("/runs/{run_id}/models/{model_id}/explain", response_model=dict)
async def explain_model(
    run_id: str,
    model_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Compute real SHAP, permutation importance, ROC/PR/CM, and residuals from the serialized model."""
    run = await db.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")

    artifact = await db.get(ModelArtifact, model_id)
    if not artifact or artifact.training_run_id != run_id:
        raise HTTPException(status_code=404, detail="Model artifact not found")

    if artifact.explainability_json:
        return artifact.explainability_json

    if not artifact.storage_key:
        raise HTTPException(status_code=400, detail="Model artifact has no serialized pipeline")

    try:
        pipeline_bytes = await asyncio.to_thread(
            s3.download_file, settings.S3_BUCKET_MODELS, artifact.storage_key
        )
        pipeline = ml_service.deserialize_pipeline(pipeline_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model pipeline: {e}")

    eval_split_key = f"projects/{run.project_id}/models/{run.id}/eval_split.joblib"
    try:
        split_bytes = await asyncio.to_thread(
            s3.download_file, settings.S3_BUCKET_MODELS, eval_split_key
        )
        eval_split = ml_service.deserialize_pipeline(split_bytes)
        X_train = eval_split["X_train"]
        X_test = eval_split["X_test"]
        y_test = eval_split["y_test"]
        target_classes = eval_split.get("target_classes") or artifact.target_classes_json
    except Exception:
        # Rebuild evaluation frame from dataset if split file missing
        dataset = await db.get(Dataset, run.dataset_id) if run.dataset_id else None
        if not dataset:
            raise HTTPException(status_code=404, detail="Evaluation data not found for this model")
        df_pd = (await _load_df(dataset)).to_pandas()
        feat_cols = run.feature_columns or [c for c in df_pd.columns if c != run.target_column]
        X_train = df_pd[feat_cols].head(200)
        X_test = X_train
        y_test = df_pd[run.target_column].head(200).tolist() if run.target_column and run.target_column in df_pd.columns else None
        target_classes = artifact.target_classes_json

    explain_payload = await asyncio.to_thread(
        explain_service.compute_explainability,
        model_id,
        pipeline,
        X_train,
        X_test,
        y_test,
        run.feature_columns or [],
        run.problem_type,
        target_classes,
    )
    artifact.explainability_json = explain_payload
    await db.flush()
    return explain_payload


# ============================================================
# HELPER
# ============================================================

async def _load_df(dataset: Dataset):
    """Load Polars DataFrame from storage for a Dataset record with local fallback support."""
    from routers.datasets import _load_dataset_df
    return await _load_dataset_df(dataset)
