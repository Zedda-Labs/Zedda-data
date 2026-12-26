"""
AutoSage Core Engine — Training Router
Handles AutoML training runs, Optuna HPO, MLflow tracking, Redis worker dispatch, and model artifact storage.
"""

import uuid
import asyncio
import logging
import time
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, HTTPException, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

import database
from database import get_db
from models.orm_models import Dataset, Project, TrainingRun, ModelArtifact, User, utc_now
from schemas import TrainingRequest, ModelResultResponse
from services import auth_service, quota_service, cache_service
from config import settings
import storage as s3

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/training", tags=["Training"])

_TRAIN_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="autosage_train")
_ACTIVE_TASKS: Set[asyncio.Task] = set()


async def wait_for_active_jobs():
    """Await pending background training tasks cleanly on shutdown."""
    pending = [t for t in list(_ACTIVE_TASKS) if not t.done()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _serialize_training_run(run: TrainingRun, artifacts) -> dict:
    model_responses = [
        ModelResultResponse(
            id=a.id,
            name=a.name,
            algorithm=a.algorithm,
            problem_type=a.problem_type,
            framework=a.framework or "sklearn",
            status=a.status,
            metrics=a.metrics_json or {},
            cv_score=a.cv_score,
            cv_std=a.cv_std,
            train_score=a.train_score,
            test_score=a.test_score,
            fit_time_ms=a.fit_time_ms,
            is_best=a.is_best,
            is_overfit=a.is_overfit,
            training_history=a.training_history_json,
            optuna_params=a.optuna_params_json,
            params=a.params_json,
            decision_threshold=a.decision_threshold,
            label_map=a.label_map_json,
            mlflow_run_id=a.mlflow_run_id,
        ).model_dump()
        for a in artifacts
    ]
    return {
        "id": run.id,
        "projectId": run.project_id,
        "datasetId": run.dataset_id,
        "problemType": run.problem_type,
        "targetColumn": run.target_column or "",
        "featureColumns": run.feature_columns or [],
        "testSize": run.test_size,
        "cvFolds": run.cv_folds,
        "status": run.status,
        "error": run.error_message,
        "durationMs": run.duration_ms or 0.0,
        "cacheHit": bool(run.cache_hit),
        "cacheKey": run.cache_key,
        "params": run.params_json or {},
        "envSnapshot": run.env_snapshot_json or {},
        "mlflowRunId": run.mlflow_run_id,
        "models": model_responses,
        "leaderboard": run.leaderboard_json or [],
        "startedAt": run.started_at.isoformat() if run.started_at else None,
        "completedAt": run.completed_at.isoformat() if run.completed_at else None,
    }


async def _execute_training_job(
    run_id: str,
    dataset_id: str,
    project_id: str,
    target_column: Optional[str],
    problem_type: str,
    test_size: float,
    cv_folds: int,
    feature_columns: Optional[list],
    include_neural_network: bool = True,
    dl_epochs: int = 20,
    cache_key: Optional[str] = None,
    enable_optuna: bool = False,
    optuna_trials: int = 8,
    custom_config: Optional[Dict[str, Any]] = None,
):
    """Run AutoML asynchronously without blocking the API event loop."""
    t0 = time.perf_counter()
    async with database.AsyncSessionLocal() as db:
        try:
            run = await db.get(TrainingRun, run_id)
            dataset = await db.get(Dataset, dataset_id)
            project = await db.get(Project, project_id)
            if not run or not dataset or not project:
                return

            run.status = "running"
            await db.commit()

            df_polars = await _load_df(dataset)
            df = await asyncio.to_thread(df_polars.to_pandas)

            from services import ml_service

            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                _TRAIN_EXECUTOR,
                ml_service.run_automl,
                df,
                target_column,
                problem_type,
                test_size,
                cv_folds,
                feature_columns,
                project_id,
                include_neural_network,
                dl_epochs,
                enable_optuna,
                optuna_trials,
                custom_config,
            )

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
            best_model_db_id = None
            total_fit_ms = 0.0

            for model_result in result["models"]:
                if model_result["status"] != "trained":
                    continue

                total_fit_ms += float(model_result.get("fitTimeMs", 0.0))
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
                    framework=model_result.get("framework", "sklearn"),
                    artifact_format="joblib",
                    training_history_json=model_result.get("trainingHistory"),
                    optuna_params_json=model_result.get("optunaParams"),
                    params_json=model_result.get("params"),
                    decision_threshold=model_result.get("decisionThreshold"),
                    label_map_json=model_result.get("labelMap"),
                    mlflow_run_id=model_result.get("mlflowRunId"),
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
                if model_result["isBest"]:
                    best_model_db_id = artifact_id

            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            run.feature_columns = result["featureColumns"]
            run.params_json = {
                **(run.params_json or {}),
                "wasSampled": bool(result.get("wasSampled", False)),
                "sampledFromRows": int(result.get("sampledFromRows", len(df))),
                "sampledRows": int(result.get("sampledRows", len(df))),
            }
            run.status = "completed"
            run.completed_at = utc_now()
            run.duration_ms = duration_ms
            run.mlflow_run_id = result.get("mlflowRunId")
            run.leaderboard_json = result["leaderboard"]
            run.best_model_id = best_model_db_id
            run.error_message = None
            if cache_key:
                run.cache_key = cache_key
                await cache_service.upsert_cache_entry(
                    db,
                    cache_key=cache_key,
                    project_id=project_id,
                    step_type="train",
                    output_entity_id=run.id,
                    duration_ms=duration_ms,
                )
            project.updated_at = utc_now()
            await quota_service.record_usage(
                db,
                project.org_id,
                "training_minutes",
                round(max(0.01, total_fit_ms / 60000.0), 4),
                project_id=project_id,
            )
            await db.commit()
        except Exception as e:
            logger.exception(f"Async training job {run_id} failed: {e}")
            await db.rollback()
            run = await db.get(TrainingRun, run_id)
            if run:
                run.status = "failed"
                run.error_message = str(e)
                run.completed_at = utc_now()
                await db.commit()


def _try_enqueue_redis_job(payload: dict) -> bool:
    if settings.WORKER_MODE != "redis":
        return False
    worker_dir = pathlib.Path(__file__).resolve().parents[2] / "ml-worker"
    if worker_dir.exists() and str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))
    try:
        from worker import enqueue_training_job
        return enqueue_training_job(payload)
    except Exception:
        return False


@router.post("/{project_id}/run", response_model=dict, status_code=status.HTTP_202_ACCEPTED)
async def start_training_run(
    project_id: str,
    request: TrainingRequest,
    wait: bool = Query(default=False),
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Queue a non-blocking AutoML training job (status: queued -> running -> completed | failed).
    Supports inline execution or out-of-process Redis ml-worker dispatch.
    """
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await quota_service.enforce_quota(db, project.org_id, "training_runs")

    if request.problem_type != "clustering" and not request.target_column:
        raise HTTPException(status_code=422, detail="target_column is required for supervised learning")

    dataset = await db.get(Dataset, request.dataset_id)
    if not dataset or dataset.project_id != project_id:
        raise HTTPException(status_code=404, detail="Dataset not found")

    custom_cfg_dict = request.custom_config.model_dump(exclude_none=True) if request.custom_config else None
    run_params = {
        "target_column": request.target_column or "",
        "problem_type": request.problem_type,
        "test_size": request.test_size,
        "cv_folds": request.cv_folds,
        "feature_columns": sorted(request.feature_columns) if request.feature_columns else None,
        "include_neural_network": request.include_neural_network,
        "dl_epochs": request.dl_epochs,
        "enable_optuna": request.enable_optuna,
        "optuna_trials": request.optuna_trials,
        "custom_config": custom_cfg_dict,
    }
    cache_key = cache_service.compute_step_cache_key(
        project_id,
        "train",
        cache_service.dataset_fingerprint(dataset),
        run_params,
    )

    if not request.force:
        hit = await cache_service.get_cache_entry(db, cache_key)
        if hit:
            cached_run = await db.get(TrainingRun, hit.output_entity_id)
            if cached_run and cached_run.project_id == project_id and cached_run.status == "completed":
                arts_res = await db.execute(
                    select(ModelArtifact).where(ModelArtifact.training_run_id == cached_run.id)
                )
                cached_arts = arts_res.scalars().all()
                all_exist = bool(cached_arts) and all(bool(a.storage_key) for a in cached_arts)
                if all_exist:
                    exists_flags = await asyncio.gather(
                        *(
                            asyncio.to_thread(s3.file_exists, settings.S3_BUCKET_MODELS, a.storage_key)
                            for a in cached_arts
                        )
                    )
                    all_exist = all(exists_flags)
                if all_exist:
                    payload = _serialize_training_run(cached_run, cached_arts)
                    payload["cacheHit"] = True
                    return payload
            await cache_service.invalidate_cache_entry(db, cache_key)

    env_snap = cache_service.collect_env_snapshot(run_params)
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
        config_json={
            "include_neural_network": request.include_neural_network,
            "dl_epochs": request.dl_epochs,
            "enable_optuna": request.enable_optuna,
            "optuna_trials": request.optuna_trials,
        },
        status="queued",
        cache_key=cache_key,
        cache_hit=False,
        params_json=run_params,
        env_snapshot_json=env_snap,
        started_at=utc_now(),
    )
    db.add(run)
    await quota_service.record_usage(db, project.org_id, "training_runs", 1, project_id=project_id)
    await db.commit()

    dispatched_redis = False
    if not wait:
        dispatched_redis = _try_enqueue_redis_job({
            "type": "tabular_train",
            "run_id": run_id,
            "dataset_id": dataset.id,
            "project_id": project_id,
            "target_column": request.target_column,
            "problem_type": request.problem_type,
            "test_size": request.test_size,
            "cv_folds": request.cv_folds,
            "feature_columns": request.feature_columns,
            "include_neural_network": request.include_neural_network,
            "dl_epochs": request.dl_epochs,
            "cache_key": cache_key,
            "enable_optuna": request.enable_optuna,
            "optuna_trials": request.optuna_trials,
            "custom_config": custom_cfg_dict,
        })

    if not dispatched_redis:
        task = asyncio.create_task(
            _execute_training_job(
                run_id=run_id,
                dataset_id=dataset.id,
                project_id=project_id,
                target_column=request.target_column,
                problem_type=request.problem_type,
                test_size=request.test_size,
                cv_folds=request.cv_folds,
                feature_columns=request.feature_columns,
                include_neural_network=request.include_neural_network,
                dl_epochs=request.dl_epochs,
                cache_key=cache_key,
                enable_optuna=request.enable_optuna,
                optuna_trials=request.optuna_trials,
                custom_config=custom_cfg_dict,
            )
        )
        _ACTIVE_TASKS.add(task)
        task.add_done_callback(_ACTIVE_TASKS.discard)

        if wait:
            await task
            async with database.AsyncSessionLocal() as poll_db:
                finished = await poll_db.get(TrainingRun, run_id)
                if finished is None:
                    raise HTTPException(
                        status_code=404,
                        detail="Training run was deleted during execution",
                    )
                if finished.status == "failed":
                    raise HTTPException(status_code=500, detail=f"AutoML training failed: {finished.error_message}")
                arts_res = await poll_db.execute(
                    select(ModelArtifact).where(ModelArtifact.training_run_id == run_id)
                )
                return _serialize_training_run(finished, arts_res.scalars().all())

    return _serialize_training_run(run, [])


@router.get("/runs/{run_id}", response_model=dict)
async def get_training_run(
    run_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Poll the status and trained models of an async training run."""
    run = await db.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    project = await db.get(Project, run.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
    arts_res = await db.execute(
        select(ModelArtifact).where(ModelArtifact.training_run_id == run_id)
    )
    return _serialize_training_run(run, arts_res.scalars().all())


@router.get("/{project_id}/runs")
async def list_training_runs(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """List all training runs for a project."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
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
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Compute real SHAP, permutation importance, ROC/PR/CM, and residuals from the serialized model."""
    run = await db.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    project = await db.get(Project, run.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    artifact = await db.get(ModelArtifact, model_id)
    if not artifact or artifact.training_run_id != run_id:
        raise HTTPException(status_code=404, detail="Model artifact not found")

    if artifact.explainability_json:
        return artifact.explainability_json

    if not artifact.storage_key:
        raise HTTPException(status_code=400, detail="Model artifact has no serialized pipeline")

    try:
        from services import artifact_security, ml_service

        artifact_security.assert_trusted_tabular_artifact(artifact, run=run)
        pipeline_bytes = await asyncio.to_thread(
            s3.download_file, settings.S3_BUCKET_MODELS, artifact.storage_key
        )
        pipeline = await asyncio.to_thread(ml_service.deserialize_pipeline, pipeline_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model pipeline: {e}")

    eval_split_key = f"projects/{run.project_id}/models/{run.id}/eval_split.joblib"
    is_in_sample = False
    try:
        split_bytes = await asyncio.to_thread(
            s3.download_file, settings.S3_BUCKET_MODELS, eval_split_key
        )
        eval_split = await asyncio.to_thread(ml_service.deserialize_pipeline, split_bytes)
        X_train = eval_split["X_train"]
        X_test = eval_split["X_test"]
        y_test = eval_split["y_test"]
        target_classes = eval_split.get("target_classes") or artifact.target_classes_json
    except Exception:
        is_in_sample = True
        dataset = await db.get(Dataset, run.dataset_id) if run.dataset_id else None
        if not dataset:
            raise HTTPException(status_code=404, detail="Evaluation data not found for this model")
        df_pl = await _load_df(dataset)
        df_pd = await asyncio.to_thread(df_pl.to_pandas)
        feat_cols = run.feature_columns or [c for c in df_pd.columns if c != run.target_column]
        X_train = df_pd[feat_cols].head(200)
        X_test = X_train
        target_classes = artifact.target_classes_json
        raw_y = df_pd[run.target_column].head(200).tolist() if run.target_column and run.target_column in df_pd.columns else None
        if raw_y is not None and run.problem_type == "classification" and isinstance(target_classes, list) and target_classes:
            cls_map = {str(lbl): idx for idx, lbl in enumerate(target_classes)}
            y_test = [cls_map.get(str(v), 0) for v in raw_y]
        elif raw_y is not None and run.problem_type == "regression":
            y_test = [float(v) for v in raw_y]
        else:
            y_test = raw_y

    from services import explain_service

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
        is_in_sample=is_in_sample,
    )
    artifact.explainability_json = explain_payload
    await db.flush()
    return explain_payload


async def _load_df(dataset: Dataset):
    from routers.datasets import _load_dataset_df
    return await _load_dataset_df(dataset)
