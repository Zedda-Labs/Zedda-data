"""
AutoSage Core Engine — Inference Router
The core investor-demo feature: a real, externally cURL-able REST prediction API.

Example:
    curl -X POST https://api.autosage.ai/api/v1/predict/dep_8f9a2b \
      -H "Authorization: Bearer sec_live_..." \
      -H "Content-Type: application/json" \
      -d '{"features": {"age": 34, "fare": 72.5, "pclass": 1}}'
"""

import io
import uuid
import secrets
import asyncio
import threading
import time
from collections import OrderedDict
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Depends, Header
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from database import get_db
from models.orm_models import Project, Deployment, ModelArtifact, TrainingRun, PredictionLog, DriftReport, utc_now
from schemas import (
    DeploymentRequest, DeploymentResponse,
    PredictRequest, PredictResponse,
    DriftReportResponse,
)
from routers.projects import build_curl_example
from services import ml_service, drift_service
from config import settings
import storage as s3

router = APIRouter(prefix="/api/v1", tags=["Inference & Deployment"])

_MODEL_CACHE_MAX = 32
_MODEL_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()


def _get_cached_pipeline(storage_key: str):
    """Thread-safe LRU pipeline loader so repeated predictions avoid disk/S3 deserialization."""
    with _MODEL_CACHE_LOCK:
        if storage_key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(storage_key)
            return _MODEL_CACHE[storage_key]

    pipeline_bytes = s3.download_file(settings.S3_BUCKET_MODELS, storage_key)
    pipeline = ml_service.deserialize_pipeline(pipeline_bytes)

    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[storage_key] = pipeline
        _MODEL_CACHE.move_to_end(storage_key)
        while len(_MODEL_CACHE) > _MODEL_CACHE_MAX:
            _MODEL_CACHE.popitem(last=False)
    return pipeline


def _compute_latency_percentiles(latencies: List[float]) -> Dict[str, float]:
    if not latencies:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(latencies, dtype=float)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
    }


# ============================================================
# DEPLOYMENT MANAGEMENT
# ============================================================

@router.post("/projects/{project_id}/deploy", response_model=DeploymentResponse)
async def deploy_model(
    project_id: str,
    request: DeploymentRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Deploy a trained model artifact as a production REST endpoint.
    Generates a unique API key and returns the endpoint URL + cURL example.
    """
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Load the model artifact
    artifact = await db.get(ModelArtifact, request.model_artifact_id)
    if not artifact:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    if not artifact.storage_key:
        raise HTTPException(status_code=400, detail="Model artifact has no serialized pipeline — re-train first")

    # Get training run for metadata
    run = await db.get(TrainingRun, artifact.training_run_id)
    if run and run.project_id != project_id:
        raise HTTPException(status_code=404, detail="Model artifact does not belong to this project")

    # Retire any existing active deployments for this project
    existing = await db.execute(
        select(Deployment)
        .where(Deployment.project_id == project_id)
        .where(Deployment.status == "active")
    )
    for dep in existing.scalars().all():
        dep.status = "retired"

    # Determine version number
    all_deps = await db.execute(
        select(func.count(Deployment.id)).where(Deployment.project_id == project_id)
    )
    version_num = (all_deps.scalar() or 0) + 1

    # Generate API key and deployment ID
    deployment_id = str(uuid.uuid4())
    api_key = f"sec_live_{secrets.token_urlsafe(32)}"
    endpoint_path = f"/api/v1/predict/{deployment_id}"

    # Load baseline distributions from training data (numeric + categorical + target)
    baseline_distributions = {}
    if run and run.feature_columns:
        try:
            from models.orm_models import Dataset
            dataset = await db.get(Dataset, run.dataset_id)
            if dataset and dataset.storage_key:
                import polars as pl
                raw_bytes = await asyncio.to_thread(
                    s3.download_file,
                    settings.S3_BUCKET_DATASETS,
                    dataset.storage_key,
                )
                buf = io.BytesIO(raw_bytes)
                df = pl.read_parquet(buf).to_pandas()
                target_series = (
                    df[run.target_column]
                    if run.target_column and run.target_column in df.columns
                    else None
                )
                baseline_distributions = drift_service.extract_baseline_distributions(
                    df,
                    run.feature_columns,
                    target_series=target_series,
                )
        except Exception:
            pass

    deployment = Deployment(
        id=deployment_id,
        project_id=project_id,
        model_artifact_id=artifact.id,
        version=f"v{version_num}",
        status="active",
        api_key=api_key,
        endpoint_path=endpoint_path,
        feature_columns=run.feature_columns if run else [],
        target_column=run.target_column if run else "",
        problem_type=artifact.problem_type,
        baseline_distributions_json=baseline_distributions,
    )
    db.add(deployment)
    project.updated_at = utc_now()
    await db.flush()

    curl_example = build_curl_example(
        endpoint_path,
        api_key,
        run.feature_columns if run else None,
    )

    return DeploymentResponse(
        id=deployment.id,
        project_id=project_id,
        version=deployment.version,
        status=deployment.status,
        api_key=api_key,
        endpoint_path=endpoint_path,
        created_at=deployment.created_at,
        curl_example=curl_example,
    )


@router.get("/projects/{project_id}/deployments")
async def list_deployments(project_id: str, db: AsyncSession = Depends(get_db)):
    """List all deployments for a project."""
    result = await db.execute(
        select(Deployment).where(Deployment.project_id == project_id)
        .order_by(Deployment.created_at.desc())
    )
    deps = result.scalars().all()
    return [
        {
            "id": d.id,
            "version": d.version,
            "status": d.status,
            "problemType": d.problem_type,
            "totalPredictions": d.total_predictions,
            "avgLatencyMs": d.avg_latency_ms,
            "createdAt": d.created_at.isoformat(),
            "endpointPath": d.endpoint_path,
        }
        for d in deps
    ]


@router.post("/projects/{project_id}/deployments/{deployment_id}/rollback")
async def rollback_deployment(
    project_id: str,
    deployment_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Retire an active deployment (rollback)."""
    deployment = await db.get(Deployment, deployment_id)
    if not deployment or deployment.project_id != project_id:
        raise HTTPException(status_code=404, detail="Deployment not found")
    deployment.status = "rolled_back"
    await db.flush()
    return {"status": "rolled_back", "deployment_id": deployment_id}


# ============================================================
# PREDICTION — The core investor demo endpoint
# ============================================================

@router.post("/predict/{deployment_id}", response_model=PredictResponse)
async def predict(
    deployment_id: str,
    request: PredictRequest,
    authorization: str = Header(...),
    db: AsyncSession = Depends(get_db),
):
    """
    Run a prediction against a deployed model.

    Authentication:
        Authorization: Bearer <api_key>

    This is the endpoint that can be hit directly from curl, Postman, or any HTTP client.
    The deployed sklearn Pipeline handles all preprocessing — raw JSON in, prediction out.
    """
    # Authenticate via API key
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid Authorization header format")

    provided_key = authorization.replace("Bearer ", "").strip()
    deployment = await db.get(Deployment, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")
    if deployment.api_key != provided_key:
        raise HTTPException(status_code=403, detail="Invalid API key")
    if deployment.status != "active":
        raise HTTPException(status_code=409, detail=f"Deployment is {deployment.status} — not accepting predictions")

    # Load the serialized sklearn Pipeline via thread-safe LRU cache
    artifact = await db.get(ModelArtifact, deployment.model_artifact_id)
    if not artifact or not artifact.storage_key:
        raise HTTPException(status_code=500, detail="Model artifact not found in storage")

    try:
        pipeline = await asyncio.to_thread(_get_cached_pipeline, artifact.storage_key)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model pipeline: {e}")

    # Align input DataFrame with expected training feature columns (missing fields -> NaN for imputer)
    try:
        input_df = pd.DataFrame([request.features])
        expected_cols = deployment.feature_columns or []
        if expected_cols:
            for col in expected_cols:
                if col not in input_df.columns:
                    input_df[col] = np.nan
            input_df = input_df[expected_cols]
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid features format: {e}")

    target_classes = artifact.target_classes_json if isinstance(artifact.target_classes_json, list) else None

    # Run prediction and measure latency
    t0 = time.perf_counter()
    try:
        raw_prediction = pipeline.predict(input_df)[0]
        if hasattr(raw_prediction, "item"):
            raw_prediction = raw_prediction.item()

        prediction = raw_prediction
        if deployment.problem_type == "classification" and target_classes is not None:
            try:
                cls_idx = int(raw_prediction)
                if 0 <= cls_idx < len(target_classes):
                    prediction = target_classes[cls_idx]
            except (TypeError, ValueError):
                pass

        probability = None
        probabilities = None

        if hasattr(pipeline, "predict_proba"):
            proba_arr = pipeline.predict_proba(input_df)[0]
            probability = float(max(proba_arr))
            try:
                classes = pipeline.classes_
                if hasattr(pipeline.named_steps.get("model", None), "classes_"):
                    classes = pipeline.named_steps["model"].classes_
                decoded_probs: Dict[str, float] = {}
                for c, p in zip(classes, proba_arr):
                    c_key = str(c)
                    if target_classes is not None:
                        try:
                            c_idx = int(c)
                            if 0 <= c_idx < len(target_classes):
                                c_key = str(target_classes[c_idx])
                        except (TypeError, ValueError):
                            pass
                    decoded_probs[c_key] = round(float(p), 4)
                probabilities = decoded_probs
            except Exception:
                pass

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    latency_ms = (time.perf_counter() - t0) * 1000
    rounded_prob = round(probability, 4) if probability is not None else None

    # Log prediction to database
    pred_log = PredictionLog(
        id=str(uuid.uuid4()),
        deployment_id=deployment_id,
        input_json=request.features,
        output_json={
            "prediction": prediction,
            "probability": rounded_prob,
        },
        latency_ms=round(latency_ms, 2),
    )
    db.add(pred_log)

    # Update deployment stats
    deployment.total_predictions = (deployment.total_predictions or 0) + 1
    n = deployment.total_predictions
    prev_avg = deployment.avg_latency_ms or 0.0
    deployment.avg_latency_ms = round((prev_avg * (n - 1) + latency_ms) / n, 2)
    await db.flush()

    return PredictResponse(
        deployment_id=deployment_id,
        prediction=prediction,
        probability=rounded_prob,
        probabilities=probabilities,
        latency_ms=round(latency_ms, 2),
        timestamp=utc_now(),
    )


# ============================================================
# DRIFT MONITORING
# ============================================================

@router.post("/projects/{project_id}/deployments/{deployment_id}/drift", response_model=dict)
async def compute_drift(
    project_id: str,
    deployment_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Compute real PSI-based drift report for a deployment.
    Compares production inference input distributions against the training baseline.
    """
    deployment = await db.get(Deployment, deployment_id)
    if not deployment or deployment.project_id != project_id:
        raise HTTPException(status_code=404, detail="Deployment not found")

    # Get recent inference logs
    logs_result = await db.execute(
        select(PredictionLog)
        .where(PredictionLog.deployment_id == deployment_id)
        .order_by(PredictionLog.created_at.desc())
        .limit(1000)
    )
    logs = logs_result.scalars().all()
    logs_data = [{"input_json": l.input_json, "output_json": l.output_json} for l in logs]

    # Compute real PSI + KS + prediction drift
    feature_cols = deployment.feature_columns or []
    baseline = deployment.baseline_distributions_json or {}

    drift_result = drift_service.compute_full_drift_report(baseline, logs_data, feature_cols)

    # Save rich drift report payload safely while staying schema-compatible
    report = DriftReport(
        id=str(uuid.uuid4()),
        deployment_id=deployment_id,
        overall_drift_score=drift_result["overallDriftScore"],
        drift_level=drift_result["driftLevel"],
        feature_psi_json={
            "scores": drift_result["featurePsi"],
            "details": drift_result["featureDetails"],
            "predictionDrift": drift_result["predictionDrift"],
            "baselineRowCount": drift_result["baselineRowCount"],
            "currentRowCount": len(logs),
        },
        recommendation=drift_result["recommendation"],
    )
    db.add(report)
    await db.flush()

    return {
        "id": report.id,
        "deploymentId": deployment_id,
        "overallDriftScore": drift_result["overallDriftScore"],
        "driftLevel": drift_result["driftLevel"],
        "featurePsi": drift_result["featurePsi"],
        "featureDetails": drift_result["featureDetails"],
        "predictionDrift": drift_result["predictionDrift"],
        "baselineRowCount": drift_result["baselineRowCount"],
        "recommendation": drift_result["recommendation"],
        "createdAt": report.created_at.isoformat(),
        "totalPredictionsAnalyzed": len(logs),
    }
