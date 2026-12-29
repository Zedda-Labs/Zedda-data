"""
AutoSage Core Engine — Inference Router
The core investor-demo feature: a real, externally cURL-able REST prediction API.

Example:
    curl -X POST https://api.autosage.ai/api/v1/predict/dep_8f9a2b \
      -H "Authorization: Bearer sec_live_..." \
      -H "Content-Type: application/json" \
      -d '{"features": {"age": 34, "fare": 72.5, "pclass": 1}}'
"""

import asyncio
import gzip
import hmac
import io
import json
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from database import get_db
from models.orm_models import (
    Project,
    Deployment,
    ModelArtifact,
    TrainingRun,
    PredictionLog,
    PredictionFeedback,
    DriftReport,
    OnlineFeatureView,
    User,
    utc_now,
)
from schemas import (
    DeploymentRequest, DeploymentResponse,
    PredictRequest, PredictResponse,
    BatchPredictRequest, BatchPredictItem, BatchPredictResponse,
    StagePredictRequest, StageBatchPredictRequest,
    FeedbackCreateRequest,
    DriftReportResponse,
    TelemetryBatchRequest,
    PostProcessingUpdateRequest,
    DeploymentFeatureBindRequest,
)
from routers.projects import build_curl_example
from services import auth_service, feature_store_service, drift_service, quota_service
from services.async_utils import extract_baseline_from_parquet, run_cpu_bound
from services.http_safety import redact_sensitive_text, safe_internal_error_detail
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

    from services import ml_service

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

async def activate_deployment_for_artifact(
    project: Project,
    artifact: ModelArtifact,
    db: AsyncSession,
    stage: str = "production",
    model_version_id: Optional[str] = None,
) -> Deployment:
    """Create and activate a Deployment for an artifact within (project, stage)."""
    run = await db.get(TrainingRun, artifact.training_run_id)
    if run and run.project_id != project.id:
        raise HTTPException(status_code=404, detail="Model artifact does not belong to this project")

    # Retire prior active deployments in the same (project, stage) only
    existing = await db.execute(
        select(Deployment)
        .where(Deployment.project_id == project.id)
        .where(Deployment.status == "active")
        .where(Deployment.stage == stage)
    )
    for dep in existing.scalars().all():
        dep.status = "retired"

    all_deps = await db.execute(
        select(func.count(Deployment.id)).where(Deployment.project_id == project.id)
    )
    version_num = (all_deps.scalar() or 0) + 1

    deployment_id = str(uuid.uuid4())
    api_key = f"sec_live_{secrets.token_urlsafe(32)}"
    endpoint_path = f"/api/v1/predict/{deployment_id}"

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
                baseline_distributions = await run_cpu_bound(
                    extract_baseline_from_parquet,
                    raw_bytes,
                    run.feature_columns,
                    run.target_column,
                    drift_service.extract_baseline_distributions,
                )
        except Exception:
            pass

    deployment = Deployment(
        id=deployment_id,
        project_id=project.id,
        model_artifact_id=artifact.id,
        version=f"v{version_num}",
        stage=stage,
        model_version_id=model_version_id,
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
    return deployment


@router.post("/projects/{project_id}/deploy", response_model=DeploymentResponse)
async def deploy_model(
    project_id: str,
    request: DeploymentRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Deploy a trained model artifact as a production (or staging) REST endpoint.
    Generates a unique API key and returns the endpoint URL + cURL example.
    """
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await quota_service.enforce_quota(db, project.org_id, "active_deployments")

    artifact = await db.get(ModelArtifact, request.model_artifact_id)
    if not artifact:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    if not artifact.storage_key:
        raise HTTPException(status_code=400, detail="Model artifact has no serialized pipeline — re-train first")

    deployment = await activate_deployment_for_artifact(
        project=project,
        artifact=artifact,
        db=db,
        stage=request.stage,
    )

    curl_example = build_curl_example(
        deployment.endpoint_path,
        deployment.api_key,
        deployment.feature_columns or None,
    )

    return DeploymentResponse(
        id=deployment.id,
        project_id=project_id,
        version=deployment.version,
        stage=deployment.stage or "production",
        status=deployment.status,
        api_key=deployment.api_key,
        endpoint_path=deployment.endpoint_path,
        created_at=deployment.created_at,
        curl_example=curl_example,
    )


@router.get("/projects/{project_id}/deployments")
async def list_deployments(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """List all deployments for a project."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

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
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Retire an active deployment (rollback)."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    deployment = await db.get(Deployment, deployment_id)
    if not deployment or deployment.project_id != project_id:
        raise HTTPException(status_code=404, detail="Deployment not found")
    deployment.status = "rolled_back"
    await db.flush()
    return {"status": "rolled_back", "deployment_id": deployment_id}


# ============================================================
# PREDICTION — The core investor demo endpoint
# ============================================================

async def _validate_tabular_artifact(deployment: Deployment, db: AsyncSession) -> ModelArtifact:
    from services import artifact_security

    if deployment.status != "active":
        raise HTTPException(status_code=409, detail=f"Deployment is {deployment.status} — not accepting predictions")

    artifact = await db.get(ModelArtifact, deployment.model_artifact_id)
    if not artifact or not artifact.storage_key:
        raise HTTPException(status_code=500, detail="Model artifact not found in storage")
    if artifact.problem_type == "vision" or artifact.artifact_format == "torch_state":
        raise HTTPException(
            status_code=400,
            detail="Vision CNN models require image input via POST /api/v1/vision/predict/{deployment_id}",
        )
    run = await db.get(TrainingRun, artifact.training_run_id)
    try:
        artifact_security.assert_trusted_tabular_artifact(artifact, run=run)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return artifact


def _align_features_dataframe(records: List[Dict[str, Any]], expected_cols: Optional[List[str]]) -> pd.DataFrame:
    input_df = pd.DataFrame(records)
    if expected_cols:
        for col in expected_cols:
            if col not in input_df.columns:
                input_df[col] = np.nan
        input_df = input_df[expected_cols]
    return input_df


def _predict_single_sync(
    pipeline: Any,
    features: Dict[str, Any],
    expected_cols: Optional[List[str]],
):
    input_df = _align_features_dataframe([features], expected_cols)
    raw_prediction = pipeline.predict(input_df)[0]
    proba_arr = pipeline.predict_proba(input_df)[0] if hasattr(pipeline, "predict_proba") else None
    classes = _extract_model_classes(pipeline) if proba_arr is not None else None
    return raw_prediction, proba_arr, classes


def _predict_batch_sync(
    pipeline: Any,
    records: List[Dict[str, Any]],
    expected_cols: Optional[List[str]],
):
    input_df = _align_features_dataframe(records, expected_cols)
    raw_preds = pipeline.predict(input_df)
    proba_matrix = pipeline.predict_proba(input_df) if hasattr(pipeline, "predict_proba") else None
    classes = _extract_model_classes(pipeline) if proba_matrix is not None else None
    return raw_preds, proba_matrix, classes


def _decode_prediction_value(raw_val: Any, problem_type: Optional[str], target_classes: Optional[List[Any]]) -> Any:
    val = raw_val.item() if hasattr(raw_val, "item") else raw_val
    if problem_type == "classification" and target_classes is not None:
        try:
            cls_idx = int(val)
            if 0 <= cls_idx < len(target_classes):
                return target_classes[cls_idx]
        except (TypeError, ValueError):
            pass
    return val


def _extract_model_classes(pipeline: Any) -> Any:
    if hasattr(pipeline, "classes_"):
        return pipeline.classes_
    if hasattr(pipeline, "named_steps") and hasattr(pipeline.named_steps.get("model", None), "classes_"):
        return pipeline.named_steps["model"].classes_
    return None


def _decode_row_probabilities(
    proba_row: Any, classes: Any, target_classes: Optional[List[Any]]
) -> tuple[Optional[float], Optional[Dict[str, float]]]:
    if proba_row is None:
        return None, None
    probability = float(max(proba_row))
    probabilities: Optional[Dict[str, float]] = None
    if classes is not None:
        try:
            decoded_probs: Dict[str, float] = {}
            for c, p in zip(classes, proba_row):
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
    return probability, probabilities


def _apply_serving_post_processing(
    raw_val: Any,
    proba_row: Any,
    classes: Any,
    problem_type: Optional[str],
    target_classes: Optional[List[Any]],
    decision_threshold: Optional[float],
    label_map: Optional[Dict[str, Any]],
) -> tuple[Any, Optional[float], Optional[Dict[str, float]]]:
    probability, probabilities = _decode_row_probabilities(proba_row, classes, target_classes)
    if (
        problem_type == "classification"
        and decision_threshold is not None
        and proba_row is not None
        and len(proba_row) == 2
    ):
        pos_prob = float(proba_row[1])
        chosen_idx = 1 if pos_prob >= float(decision_threshold) else 0
        if classes is not None and len(classes) == 2:
            raw_val = classes[chosen_idx]
        else:
            raw_val = chosen_idx

    prediction = _decode_prediction_value(raw_val, problem_type, target_classes)
    if isinstance(label_map, dict):
        if str(prediction) in label_map:
            prediction = label_map[str(prediction)]
        elif raw_val is not None and str(raw_val) in label_map:
            prediction = label_map[str(raw_val)]
    return prediction, probability, probabilities


async def execute_deployment_prediction(
    deployment: Deployment,
    features: Dict[str, Any],
    db: AsyncSession,
    *,
    entity_id: Optional[str] = None,
    feature_view_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> PredictResponse:
    """Shared prediction runner with atomic pre-inference quota reservation and PredictionLog."""
    artifact = await _validate_tabular_artifact(deployment, db)
    project_obj = await db.get(Project, deployment.project_id)
    org_id = project_obj.org_id if project_obj else None

    reservation = await quota_service.reserve_quota(
        org_id,
        "predictions",
        quantity=1.0,
        project_id=deployment.project_id,
        idempotency_key=idempotency_key,
    )

    try:
        merged_features = dict(features or {})
        feature_cache_hit: Optional[bool] = None
        feature_lookup_ms: Optional[float] = None
        hydrated_count = 0
        feature_backend: Optional[str] = None

        clean_eid = str(entity_id).strip() if entity_id is not None else ""
        if clean_eid:
            target_fv_id = feature_view_id or deployment.feature_view_id
            if not target_fv_id:
                raise HTTPException(
                    status_code=400,
                    detail="entity_id supplied, but no feature_view_id is specified or bound to this deployment",
                )
            fv = await db.get(OnlineFeatureView, target_fv_id)
            if not fv or fv.project_id != deployment.project_id:
                raise HTTPException(status_code=404, detail="Linked OnlineFeatureView not found for deployment project")

            lookup = await feature_store_service.aget_entity_features(target_fv_id, clean_eid)
            feature_cache_hit = bool(lookup["cache_hit"])
            feature_lookup_ms = float(lookup["lookup_latency_ms"])
            feature_backend = str(lookup["backend"])
            cached_feats = lookup["features"] or {}

            req_cols = list(deployment.feature_columns or [])
            if not feature_cache_hit and any(c not in merged_features for c in req_cols):
                raise HTTPException(
                    status_code=404,
                    detail=f"Entity '{clean_eid}' not found in Online Feature Store '{fv.name}'",
                )

            for k, v in cached_feats.items():
                if k not in merged_features:
                    merged_features[k] = v
                    hydrated_count += 1

        try:
            pipeline = await asyncio.to_thread(_get_cached_pipeline, artifact.storage_key)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=redact_sensitive_text(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=safe_internal_error_detail("Failed to load model pipeline", e))

        target_classes = artifact.target_classes_json if isinstance(artifact.target_classes_json, list) else None
        threshold = artifact.decision_threshold
        label_map = artifact.label_map_json if isinstance(artifact.label_map_json, dict) else None

        t0 = time.perf_counter()
        try:
            raw_prediction, proba_arr, classes = await run_cpu_bound(
                _predict_single_sync,
                pipeline,
                merged_features,
                deployment.feature_columns,
            )
            prediction, probability, probabilities = _apply_serving_post_processing(
                raw_prediction,
                proba_arr,
                classes,
                deployment.problem_type,
                target_classes,
                threshold,
                label_map,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=safe_internal_error_detail("Prediction execution failed", e))
    except Exception:
        await quota_service.release_quota(reservation)
        raise

    await quota_service.commit_quota(reservation)
    latency_ms = (time.perf_counter() - t0) * 1000
    rounded_prob = round(probability, 4) if probability is not None else None

    pred_log_id = str(uuid.uuid4())
    pred_log = PredictionLog(
        id=pred_log_id,
        deployment_id=deployment.id,
        input_json=merged_features,
        output_json={
            "prediction": prediction,
            "probability": rounded_prob,
            **({"entity_id": clean_eid, "feature_cache_hit": feature_cache_hit} if clean_eid else {}),
        },
        latency_ms=round(latency_ms, 2),
    )
    db.add(pred_log)

    new_total, new_avg = await quota_service.record_deployment_prediction_stats(
        db, deployment.id, 1, latency_ms
    )
    deployment.total_predictions = new_total
    deployment.avg_latency_ms = new_avg

    return PredictResponse(
        deployment_id=deployment.id,
        prediction_id=pred_log_id,
        model_version=deployment.version,
        stage=deployment.stage or "production",
        prediction=prediction,
        probability=rounded_prob,
        probabilities=probabilities,
        latency_ms=round(latency_ms, 2),
        timestamp=utc_now(),
        feature_cache_hit=feature_cache_hit,
        feature_lookup_ms=feature_lookup_ms,
        hydrated_features_count=hydrated_count,
        feature_backend=feature_backend,
    )


async def execute_deployment_batch_prediction(
    deployment: Deployment,
    records: List[Dict[str, Any]],
    db: AsyncSession,
    *,
    idempotency_key: Optional[str] = None,
) -> BatchPredictResponse:
    """Vectorized BentoML-style micro-batch inference across N tabular/PyTorch-MLP records."""
    artifact = await _validate_tabular_artifact(deployment, db)
    project_obj = await db.get(Project, deployment.project_id)
    org_id = project_obj.org_id if project_obj else None
    count = len(records)

    reservation = await quota_service.reserve_quota(
        org_id,
        "predictions",
        quantity=float(count),
        project_id=deployment.project_id,
        idempotency_key=idempotency_key,
    )

    try:
        try:
            pipeline = await asyncio.to_thread(_get_cached_pipeline, artifact.storage_key)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=redact_sensitive_text(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=safe_internal_error_detail("Failed to load model pipeline", e))

        target_classes = artifact.target_classes_json if isinstance(artifact.target_classes_json, list) else None
        threshold = artifact.decision_threshold
        label_map = artifact.label_map_json if isinstance(artifact.label_map_json, dict) else None

        t0 = time.perf_counter()
        try:
            raw_preds, proba_matrix, classes = await run_cpu_bound(
                _predict_batch_sync,
                pipeline,
                records,
                deployment.feature_columns,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=safe_internal_error_detail("Batch prediction execution failed", e))
    except Exception:
        await quota_service.release_quota(reservation)
        raise

    await quota_service.commit_quota(reservation)
    batch_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    per_item_latency_ms = round(batch_latency_ms / max(count, 1), 3)

    items: List[BatchPredictItem] = []
    for idx in range(count):
        proba_row = proba_matrix[idx] if proba_matrix is not None else None
        prediction, probability, probabilities = _apply_serving_post_processing(
            raw_preds[idx],
            proba_row,
            classes,
            deployment.problem_type,
            target_classes,
            threshold,
            label_map,
        )
        rounded_prob = round(probability, 4) if probability is not None else None

        pred_log_id = str(uuid.uuid4())
        db.add(
            PredictionLog(
                id=pred_log_id,
                deployment_id=deployment.id,
                input_json=records[idx],
                output_json={
                    "prediction": prediction,
                    "probability": rounded_prob,
                    "batch_index": idx,
                    "batch_size": count,
                },
                latency_ms=per_item_latency_ms,
            )
        )
        items.append(
            BatchPredictItem(
                index=idx,
                prediction_id=pred_log_id,
                prediction=prediction,
                probability=rounded_prob,
                probabilities=probabilities,
            )
        )

    new_total, new_avg = await quota_service.record_deployment_prediction_stats(
        db, deployment.id, count, per_item_latency_ms * count
    )
    deployment.total_predictions = new_total
    deployment.avg_latency_ms = new_avg

    return BatchPredictResponse(
        deployment_id=deployment.id,
        model_version=deployment.version,
        stage=deployment.stage or "production",
        count=count,
        batch_latency_ms=batch_latency_ms,
        per_item_latency_ms=per_item_latency_ms,
        predictions=items,
        timestamp=utc_now(),
    )


async def _resolve_stage_deployment(
    project_id: str,
    stage: str,
    model_name: Optional[str],
    raw_request: Request,
    authorization: Optional[str],
    db: AsyncSession,
) -> Deployment:
    from models.orm_models import RegisteredModel, ModelVersion
    from services.governance_service import record_audit_log

    # Extract credential strictly — missing Authorization/X-API-Key is NEVER permitted.
    provided_token = ""
    if authorization is not None:
        if not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Invalid Authorization header format")
        provided_token = authorization.split(" ", 1)[1].strip()
    elif raw_request.headers.get("X-API-Key"):
        provided_token = (raw_request.headers.get("X-API-Key") or "").strip()

    if not provided_token:
        raise HTTPException(
            status_code=401,
            detail="Authentication required (Bearer deployment API key, JWT, or X-API-Key)",
        )

    user: Optional[User] = None
    token_dep: Optional[Deployment] = None
    if provided_token.startswith("sec_live_"):
        dep_res = await db.execute(select(Deployment).where(Deployment.api_key == provided_token))
        token_dep = dep_res.scalar_one_or_none()
        if not token_dep or not hmac.compare_digest(token_dep.api_key or "", provided_token):
            raise HTTPException(status_code=403, detail="Invalid API key for stage inference")
        if token_dep.project_id != project_id:
            raise HTTPException(status_code=403, detail="API key does not belong to target project")
        if token_dep.status != "active":
            raise HTTPException(status_code=403, detail=f"Deployment API key is {token_dep.status}")
        if (token_dep.stage or "production") != stage:
            raise HTTPException(
                status_code=403,
                detail=f"Deployment API key is scoped to '{token_dep.stage}', not '{stage}'",
            )
    else:
        user = await auth_service.get_optional_user(raw_request, db)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required")
        project = await db.get(Project, project_id)
        auth_service.enforce_project_access(project, user, require_write=False)

    deployment: Optional[Deployment] = None
    if model_name:
        rm_res = await db.execute(
            select(RegisteredModel)
            .where(RegisteredModel.project_id == project_id)
            .where(RegisteredModel.name == model_name)
        )
        rm = rm_res.scalar_one_or_none()
        if not rm:
            raise HTTPException(status_code=404, detail=f"Registered model '{model_name}' not found")
        mv_res = await db.execute(
            select(ModelVersion)
            .where(ModelVersion.registered_model_id == rm.id)
            .where(ModelVersion.stage == stage)
            .order_by(ModelVersion.version.desc())
        )
        mv = mv_res.scalars().first()
        if mv and mv.deployment_id:
            dep = await db.get(Deployment, mv.deployment_id)
            if dep and dep.status == "active" and dep.project_id == project_id and (dep.stage or "production") == stage:
                deployment = dep

    if deployment is None and not model_name:
        dep_res = await db.execute(
            select(Deployment)
            .where(Deployment.project_id == project_id)
            .where(Deployment.stage == stage)
            .where(Deployment.status == "active")
            .order_by(Deployment.created_at.desc())
        )
        deployment = dep_res.scalars().first()

    if deployment is None:
        raise HTTPException(
            status_code=404,
            detail=f"No active {stage} deployment found for project '{project_id}'"
            + (f" and model '{model_name}'" if model_name else ""),
        )

    if token_dep is not None:
        if token_dep.id != deployment.id or not hmac.compare_digest(deployment.api_key or "", provided_token):
            record_audit_log(
                db,
                project_id,
                "deployment",
                deployment.id,
                "auth_rejected",
                actor="sdk",
                details={"stage": stage},
            )
            raise HTTPException(status_code=403, detail="Invalid API key for stage inference")

    return deployment


async def _authorize_deployment_key(
    deployment_id: str,
    authorization: str,
    db: AsyncSession,
) -> Deployment:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Invalid Authorization header format")
    provided_key = authorization.split(" ", 1)[1].strip()
    deployment = await db.get(Deployment, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")
    if not provided_key or not hmac.compare_digest(deployment.api_key or "", provided_key):
        raise HTTPException(status_code=403, detail="Invalid API key")
    return deployment


@router.post("/predict/{deployment_id}", response_model=PredictResponse)
async def predict(
    deployment_id: str,
    request: PredictRequest,
    authorization: str = Header(...),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    db: AsyncSession = Depends(get_db),
):
    """Run a prediction against a deployed model authenticated via Bearer API key."""
    deployment = await _authorize_deployment_key(deployment_id, authorization, db)
    return await execute_deployment_prediction(
        deployment,
        request.features,
        db,
        entity_id=request.entity_id,
        feature_view_id=request.feature_view_id,
        idempotency_key=idempotency_key,
    )


@router.post("/predict/{deployment_id}/batch", response_model=BatchPredictResponse)
async def predict_batch(
    deployment_id: str,
    request: BatchPredictRequest,
    authorization: str = Header(...),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    db: AsyncSession = Depends(get_db),
):
    """Run vectorized micro-batch prediction across up to 500 records against a deployment."""
    deployment = await _authorize_deployment_key(deployment_id, authorization, db)
    return await execute_deployment_batch_prediction(
        deployment, request.records, db, idempotency_key=idempotency_key
    )


@router.post("/inference/predict", response_model=PredictResponse)
async def stage_predict(
    request: StagePredictRequest,
    raw_request: Request,
    authorization: Optional[str] = Header(default=None),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    db: AsyncSession = Depends(get_db),
):
    """Stage-resolved single prediction endpoint for AutoSage SDK & promoted Registry models."""
    deployment = await _resolve_stage_deployment(
        request.project_id, request.stage, request.model_name, raw_request, authorization, db
    )
    return await execute_deployment_prediction(
        deployment,
        request.features,
        db,
        entity_id=request.entity_id,
        feature_view_id=request.feature_view_id,
        idempotency_key=idempotency_key,
    )


@router.post("/inference/predict-batch", response_model=BatchPredictResponse)
async def stage_predict_batch(
    request: StageBatchPredictRequest,
    raw_request: Request,
    authorization: Optional[str] = Header(default=None),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    db: AsyncSession = Depends(get_db),
):
    """Stage-resolved vectorized batch prediction endpoint across up to 500 records."""
    deployment = await _resolve_stage_deployment(
        request.project_id, request.stage, request.model_name, raw_request, authorization, db
    )
    return await execute_deployment_batch_prediction(
        deployment, request.records, db, idempotency_key=idempotency_key
    )


def _feedback_matches(predicted: Any, actual: Any) -> Optional[bool]:
    if predicted is None:
        return None
    try:
        if isinstance(predicted, (int, float)) and isinstance(actual, (int, float)):
            return abs(float(predicted) - float(actual)) < 1e-6
        return str(predicted).strip().lower() == str(actual).strip().lower()
    except Exception:
        return str(predicted) == str(actual)


async def _authorize_deployment_resource(
    deployment_id: str,
    raw_request: Request,
    db: AsyncSession,
    *,
    require_write: bool,
) -> tuple[Deployment, Optional[User], Optional[Deployment]]:
    user, token_dep = await auth_service.resolve_deployment_or_user(raw_request, db)
    deployment = await db.get(Deployment, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")
    if token_dep is not None:
        if token_dep.id != deployment.id or token_dep.status != "active":
            raise HTTPException(status_code=403, detail="Deployment key does not match active deployment")
        return deployment, None, token_dep
    project = await db.get(Project, deployment.project_id)
    auth_service.enforce_project_access(project, user, require_write=require_write)
    return deployment, user, None


@router.post("/deployments/{deployment_id}/feedback", response_model=dict)
async def submit_feedback(
    deployment_id: str,
    request: FeedbackCreateRequest,
    raw_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Record real ground-truth feedback for a prediction or deployment."""
    from services.governance_service import record_audit_log

    deployment, user, token_dep = await _authorize_deployment_resource(
        deployment_id, raw_request, db, require_write=True
    )

    pred_log: Optional[PredictionLog] = None
    if request.prediction_log_id:
        pred_log = await db.get(PredictionLog, request.prediction_log_id)
        if not pred_log or pred_log.deployment_id != deployment_id:
            raise HTTPException(status_code=404, detail="Prediction log not found for this deployment")

    predicted_val = (pred_log.output_json or {}).get("prediction") if pred_log else None
    is_correct = _feedback_matches(predicted_val, request.actual_value) if pred_log else None

    fb = PredictionFeedback(
        id=str(uuid.uuid4()),
        deployment_id=deployment_id,
        prediction_log_id=pred_log.id if pred_log else None,
        actual_json={"value": request.actual_value},
        is_correct=is_correct,
        source=request.source,
        metadata_json=request.metadata,
        created_at=utc_now(),
    )
    db.add(fb)
    record_audit_log(
        db,
        deployment.project_id,
        "deployment",
        deployment_id,
        "feedback_logged",
        actor=request.source,
        details={"predictionLogId": fb.prediction_log_id, "isCorrect": is_correct},
    )
    await db.flush()

    return {
        "id": fb.id,
        "deploymentId": deployment_id,
        "predictionLogId": fb.prediction_log_id,
        "actualValue": request.actual_value,
        "isCorrect": is_correct,
        "source": fb.source,
        "createdAt": fb.created_at.isoformat(),
    }


@router.get("/deployments/{deployment_id}/feedback", response_model=dict)
async def get_feedback_summary(
    deployment_id: str,
    raw_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Return recorded feedback items and measured ground-truth accuracy for a deployment."""
    deployment, _, _ = await _authorize_deployment_resource(
        deployment_id, raw_request, db, require_write=False
    )

    res = await db.execute(
        select(PredictionFeedback)
        .where(PredictionFeedback.deployment_id == deployment_id)
        .order_by(PredictionFeedback.created_at.desc())
        .limit(200)
    )
    items = res.scalars().all()
    evaluated = [x for x in items if x.is_correct is not None]
    correct = sum(1 for x in evaluated if x.is_correct)
    accuracy = round(correct / len(evaluated), 4) if evaluated else None

    return {
        "deploymentId": deployment_id,
        "totalFeedback": len(items),
        "evaluatedCount": len(evaluated),
        "correctCount": correct,
        "accuracy": accuracy,
        "items": [
            {
                "id": f.id,
                "deploymentId": f.deployment_id,
                "predictionLogId": f.prediction_log_id,
                "actualValue": (f.actual_json or {}).get("value"),
                "isCorrect": f.is_correct,
                "source": f.source,
                "createdAt": f.created_at.isoformat() if f.created_at else None,
            }
            for f in items
        ],
    }


# ============================================================
# DRIFT MONITORING
# ============================================================

@router.post("/projects/{project_id}/deployments/{deployment_id}/drift", response_model=dict)
async def compute_drift(
    project_id: str,
    deployment_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Compute real PSI-based drift report for a deployment.
    Compares production inference input distributions against the training baseline.
    """
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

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

    drift_result = await run_cpu_bound(drift_service.compute_full_drift_report, baseline, logs_data, feature_cols)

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


_MAX_GZIP_TELEMETRY_BYTES = 10 * 1024 * 1024


@router.post("/ingest/telemetry-batch", response_model=dict)
async def ingest_telemetry_batch(
    raw_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Ingest batched (optionally gzip-compressed) SDK / edge ONNX inference telemetry into PredictionLog."""
    from services import upload_security

    user, token_dep = await auth_service.resolve_deployment_or_user(raw_request, db)
    raw_body = await upload_security.read_request_body_bounded(
        raw_request, max_bytes=_MAX_GZIP_TELEMETRY_BYTES, label="Telemetry payload"
    )
    if (raw_request.headers.get("content-encoding") or "").lower().strip() == "gzip":
        raw_body = upload_security.decompress_gzip_bounded(
            raw_body,
            max_compressed_bytes=_MAX_GZIP_TELEMETRY_BYTES,
            max_decompressed_bytes=_MAX_GZIP_TELEMETRY_BYTES,
        )
    if len(raw_body) > _MAX_GZIP_TELEMETRY_BYTES:
        raise HTTPException(status_code=413, detail="Telemetry payload exceeds 10MB limit")

    try:
        payload_dict = json.loads(raw_body.decode("utf-8"))
        req = TelemetryBatchRequest(**payload_dict)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid telemetry batch payload: {e}")

    target_dep: Optional[Deployment] = None
    if req.deployment_id:
        target_dep = await db.get(Deployment, req.deployment_id)
        if not target_dep:
            raise HTTPException(status_code=404, detail="Deployment not found")
        if token_dep is not None and token_dep.id != target_dep.id:
            raise HTTPException(status_code=403, detail="Deployment key does not match deployment_id")
    elif token_dep is not None:
        target_dep = token_dep
    else:
        raise HTTPException(status_code=400, detail="deployment_id is required when using user authentication")

    project = await db.get(Project, target_dep.project_id)
    if token_dep is None:
        auth_service.enforce_project_access(project, user, require_write=True)

    if target_dep.status != "active":
        raise HTTPException(status_code=409, detail=f"Deployment is {target_dep.status}")

    count = len(req.records)
    reservation = await quota_service.reserve_quota(
        project.org_id if project else None,
        "predictions",
        quantity=float(count),
        project_id=project.id if project else None,
    )
    try:
        total_lat = 0.0
        for rec in req.records:
            total_lat += float(rec.latency_ms or 0.0)
            db.add(
                PredictionLog(
                    id=str(uuid.uuid4()),
                    deployment_id=target_dep.id,
                    input_json=rec.input or {},
                    output_json={
                        "prediction": rec.prediction,
                        "probability": rec.probability,
                        "source": rec.source,
                    },
                    latency_ms=round(float(rec.latency_ms or 0.0), 3),
                )
            )
    except Exception:
        await quota_service.release_quota(reservation)
        raise

    await quota_service.commit_quota(reservation)
    new_total, new_avg = await quota_service.record_deployment_prediction_stats(
        db, target_dep.id, count, total_lat
    )
    target_dep.total_predictions = new_total
    target_dep.avg_latency_ms = new_avg

    return {
        "ingested": count,
        "deployment_id": target_dep.id,
        "total_predictions": target_dep.total_predictions,
        "avg_latency_ms": target_dep.avg_latency_ms,
    }


@router.patch("/deployments/{deployment_id}/post-processing", response_model=dict)
async def update_deployment_post_processing(
    deployment_id: str,
    request: PostProcessingUpdateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Persist declarative Low-Code classification threshold and output label mapping onto the deployed artifact."""
    deployment = await db.get(Deployment, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")
    project = await db.get(Project, deployment.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    artifact = await db.get(ModelArtifact, deployment.model_artifact_id)
    if not artifact:
        raise HTTPException(status_code=404, detail="Model artifact not found")

    artifact.decision_threshold = request.decision_threshold
    artifact.label_map_json = request.label_map
    await db.flush()
    return {
        "deployment_id": deployment.id,
        "artifact_id": artifact.id,
        "decision_threshold": artifact.decision_threshold,
        "label_map": artifact.label_map_json,
    }


@router.patch("/deployments/{deployment_id}/feature-view", response_model=dict)
async def bind_deployment_feature_view(
    deployment_id: str,
    request: DeploymentFeatureBindRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Bind or unbind an OnlineFeatureView for sub-5ms entity feature hydration during online prediction."""
    deployment = await db.get(Deployment, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")
    project = await db.get(Project, deployment.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    if request.feature_view_id:
        fv = await db.get(OnlineFeatureView, request.feature_view_id)
        if not fv or fv.project_id != deployment.project_id:
            raise HTTPException(status_code=404, detail="OnlineFeatureView not found in deployment project")
        deployment.feature_view_id = fv.id
        deployment.entity_key_column = request.entity_key_column or fv.entity_key
    else:
        deployment.feature_view_id = None
        deployment.entity_key_column = None

    await db.flush()
    return {
        "deployment_id": deployment.id,
        "feature_view_id": deployment.feature_view_id,
        "entity_key_column": deployment.entity_key_column,
    }
