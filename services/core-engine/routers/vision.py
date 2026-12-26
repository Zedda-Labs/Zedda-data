"""
AutoSage Core Engine — Computer Vision Router (Task 4.1)
Handles labeled image ZIP & YOLO bounding-box ZIP upload, sample generation,
PyTorch CNN / ResNet18 / MobileNetV3 / YOLO async training, and multipart/base64 image inference.
"""

import asyncio
import base64
import logging
import threading
import uuid
from collections import OrderedDict
from typing import List, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

import database
from config import settings
from database import get_db
from models.orm_models import (
    Deployment,
    Dataset,
    ModelArtifact,
    PredictionLog,
    Project,
    TrainingRun,
    User,
    utc_now,
)
from routers.training import _ACTIVE_TASKS, _TRAIN_EXECUTOR, _serialize_training_run, _try_enqueue_redis_job
from schemas import VisionTrainRequest
from services import auth_service, quota_service, upload_security
import storage as s3

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/vision", tags=["Computer Vision & Deep Learning"])

_MAX_VISION_ZIP_BYTES = 100 * 1024 * 1024
_MAX_VISION_IMAGE_BYTES = 15 * 1024 * 1024
_MAX_VISION_BATCH_TOTAL_BYTES = 64 * 1024 * 1024

_VISION_CACHE_MAX = 16
_VISION_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_VISION_CACHE_LOCK = threading.Lock()


def _get_cached_vision_model(storage_key: str) -> dict:
    with _VISION_CACHE_LOCK:
        if storage_key in _VISION_CACHE:
            _VISION_CACHE.move_to_end(storage_key)
            return _VISION_CACHE[storage_key]

    from services import cv_service

    ckpt_bytes = s3.download_file(settings.S3_BUCKET_MODELS, storage_key)
    loaded = cv_service.load_vision_checkpoint(ckpt_bytes)

    with _VISION_CACHE_LOCK:
        _VISION_CACHE[storage_key] = loaded
        _VISION_CACHE.move_to_end(storage_key)
        while len(_VISION_CACHE) > _VISION_CACHE_MAX:
            _VISION_CACHE.popitem(last=False)
    return loaded


async def _persist_vision_dataset(
    project: Project,
    name: str,
    original_filename: str,
    zip_bytes: bytes,
    db: AsyncSession,
    task_type: Optional[str] = None,
) -> dict:
    try:
        from services import cv_service

        vision_profile = await asyncio.to_thread(cv_service.profile_vision_zip, zip_bytes, task_type)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to read image ZIP: {e}")

    dataset_id = str(uuid.uuid4())
    storage_key = f"projects/{project.id}/datasets/{dataset_id}/images.zip"
    await asyncio.to_thread(
        s3.upload_file,
        zip_bytes,
        settings.S3_BUCKET_DATASETS,
        storage_key,
        "application/zip",
    )

    dataset = Dataset(
        id=dataset_id,
        project_id=project.id,
        name=name,
        original_filename=original_filename,
        format="image_zip",
        stage="raw",
        modality="vision",
        file_size_bytes=len(zip_bytes),
        row_count=vision_profile["totalImages"],
        col_count=vision_profile["numClasses"],
        storage_key=storage_key,
        profile_json=vision_profile,
        metadata_json={
            "taskType": vision_profile.get("taskType", "classification"),
            "classes": vision_profile["classes"],
            "classCounts": vision_profile["classCounts"],
            "avgWidth": vision_profile["avgWidth"],
            "avgHeight": vision_profile["avgHeight"],
            "totalBoxes": vision_profile.get("totalBoxes"),
        },
        created_at=utc_now(),
    )
    db.add(dataset)
    project.updated_at = utc_now()
    await db.flush()

    return {
        "dataset": {
            "id": dataset.id,
            "project_id": dataset.project_id,
            "name": dataset.name,
            "original_filename": dataset.original_filename,
            "format": dataset.format,
            "modality": dataset.modality,
            "row_count": dataset.row_count,
            "col_count": dataset.col_count,
            "created_at": dataset.created_at.isoformat(),
        },
        "profile": vision_profile,
    }


@router.post("/{project_id}/datasets/upload-zip", response_model=dict)
async def upload_vision_zip(
    project_id: str,
    file: UploadFile = File(...),
    name: Optional[str] = Form(default=None),
    task_type: Optional[str] = Form(default=None),
    user: Optional[auth_service.AuthContext] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Upload a .zip archive organized by class folders OR YOLO bounding-box format (`images/` + `labels/`)."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    filename = file.filename or "vision_dataset.zip"
    if not filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Vision upload requires a .zip archive")

    max_zip_bytes = _MAX_VISION_ZIP_BYTES
    if project.org_id:
        plan = await quota_service.get_org_plan(db, project.org_id)
        max_zip_bytes = min(_MAX_VISION_ZIP_BYTES, max(1, int(plan.max_csv_size_mb)) * 1024 * 1024)

    try:
        zip_bytes = await upload_security.read_upload_bounded(
            file,
            max_bytes=max_zip_bytes,
            label="Vision ZIP archive",
        )
    except HTTPException as exc:
        if exc.status_code == 413 and project.org_id and max_zip_bytes < _MAX_VISION_ZIP_BYTES:
            await quota_service.enforce_quota(
                db, project.org_id, "csv_size", file_size_bytes=max_zip_bytes + 1
            )
        raise

    await quota_service.enforce_quota(db, project.org_id, "csv_size", file_size_bytes=len(zip_bytes))
    clean_name = (name or "").strip() or filename.rsplit(".", 1)[0]
    return await _persist_vision_dataset(project, clean_name, filename, zip_bytes, db, task_type=task_type)


@router.post("/{project_id}/datasets/sample", response_model=dict)
async def create_sample_vision_dataset(
    project_id: str,
    samples_per_class: int = 16,
    task_type: str = Query(default="classification", pattern="^(classification|object_detection)$"),
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a built-in industrial defect inspection dataset (classification or YOLO object detection)."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    from services import cv_service

    if task_type == "object_detection":
        bounded = max(8, min(int(samples_per_class) * 2, 48))
        zip_bytes = await asyncio.to_thread(cv_service.generate_synthetic_detection_zip, bounded, 64)
        return await _persist_vision_dataset(
            project,
            "Defect Bounding Boxes (YOLO Sample)",
            "defect_yolo_sample.zip",
            zip_bytes,
            db,
            task_type="object_detection",
        )

    bounded = max(4, min(int(samples_per_class), 40))
    zip_bytes = await asyncio.to_thread(cv_service.generate_synthetic_vision_zip, bounded, 48)
    return await _persist_vision_dataset(
        project,
        "Surface Defect Inspection (Sample)",
        "surface_defects_sample.zip",
        zip_bytes,
        db,
        task_type="classification",
    )


@router.get("/datasets/{dataset_id}/preview", response_model=dict)
async def preview_vision_dataset(
    dataset_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return class counts and thumbnail previews for an image dataset."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset or dataset.modality != "vision":
        raise HTTPException(status_code=404, detail="Vision dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    if dataset.profile_json and dataset.profile_json.get("thumbnails"):
        return dataset.profile_json

    from services import cv_service

    zip_bytes = await asyncio.to_thread(s3.download_file, settings.S3_BUCKET_DATASETS, dataset.storage_key)
    prof = await asyncio.to_thread(cv_service.profile_vision_zip, zip_bytes)
    dataset.profile_json = prof
    await db.flush()
    return prof


async def _execute_vision_training_job(
    run_id: str,
    dataset_id: str,
    project_id: str,
    epochs: int,
    image_size: int,
    learning_rate: float,
    test_size: float,
    architecture: str = "compact_cnn",
    pretrained: bool = True,
    task_type: str = "classification",
):
    async with database.AsyncSessionLocal() as db:
        try:
            run = await db.get(TrainingRun, run_id)
            dataset = await db.get(Dataset, dataset_id)
            project = await db.get(Project, project_id)
            if not run or not dataset or not project:
                return

            run.status = "running"
            await db.commit()

            from services import cv_service

            zip_bytes = await asyncio.to_thread(s3.download_file, settings.S3_BUCKET_DATASETS, dataset.storage_key)
            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(
                _TRAIN_EXECUTOR,
                cv_service.train_vision_cnn,
                zip_bytes,
                epochs,
                image_size,
                learning_rate,
                16,
                test_size,
                42,
                architecture,
                pretrained,
                task_type,
            )

            artifact_id = res["id"]
            storage_key = f"projects/{project_id}/models/{run_id}/{artifact_id}.pt"
            await asyncio.to_thread(
                s3.upload_file,
                res["checkpointBytes"],
                settings.S3_BUCKET_MODELS,
                storage_key,
                "application/octet-stream",
            )

            artifact = ModelArtifact(
                id=artifact_id,
                training_run_id=run_id,
                name=res["name"],
                algorithm=res["algorithm"],
                problem_type="vision",
                framework=res.get("framework", "pytorch"),
                artifact_format="torch_state",
                training_history_json=res["trainingHistory"],
                status="trained",
                metrics_json=res["metrics"],
                cv_score=res["cvScore"],
                cv_std=0.0,
                train_score=res["trainScore"],
                test_score=res["testScore"],
                fit_time_ms=res["fitTimeMs"],
                is_best=True,
                is_overfit=res["isOverfit"],
                storage_key=storage_key,
                target_classes_json=res["targetClasses"],
                explainability_json=res["explainability"],
            )
            db.add(artifact)
            run.status = "completed"
            run.completed_at = utc_now()
            run.leaderboard_json = [{"name": res["name"], "score": res["metrics"]["accuracy"], "metric": "accuracy"}]
            run.best_model_id = artifact_id
            run.error_message = None
            project.updated_at = utc_now()
            await db.commit()
        except Exception as e:
            logger.exception(f"Async vision job {run_id} failed: {e}")
            await db.rollback()
            run = await db.get(TrainingRun, run_id)
            if run:
                run.status = "failed"
                run.error_message = str(e)
                run.completed_at = utc_now()
                await db.commit()


@router.post("/{project_id}/train", response_model=dict, status_code=status.HTTP_202_ACCEPTED)
async def start_vision_training(
    project_id: str,
    request: VisionTrainRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Queue a non-blocking PyTorch Vision (CNN / ResNet18 / MobileNetV3 / YOLO) training job."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await quota_service.enforce_quota(db, project.org_id, "training_runs")

    dataset = await db.get(Dataset, request.dataset_id)
    if not dataset or dataset.project_id != project_id or dataset.modality != "vision":
        raise HTTPException(status_code=404, detail="Vision dataset not found")

    inferred_task = (dataset.metadata_json or {}).get("taskType") or request.task_type
    effective_arch = "yolo_detector" if inferred_task == "object_detection" else request.architecture
    effective_task = "object_detection" if effective_arch == "yolo_detector" else request.task_type

    run_id = str(uuid.uuid4())
    run = TrainingRun(
        id=run_id,
        project_id=project_id,
        dataset_id=dataset.id,
        problem_type="vision",
        target_column="label",
        feature_columns=["image_rgb"],
        test_size=request.test_size,
        cv_folds=2,
        config_json={
            "architecture": effective_arch,
            "pretrained": request.pretrained,
            "task_type": effective_task,
        },
        status="queued",
        started_at=utc_now(),
    )
    db.add(run)
    await quota_service.record_usage(db, project.org_id, "training_runs", 1, project_id=project_id)
    await db.commit()

    dispatched_redis = _try_enqueue_redis_job({
        "type": "vision_train",
        "run_id": run_id,
        "dataset_id": dataset.id,
        "project_id": project_id,
        "epochs": request.epochs,
        "image_size": request.image_size,
        "learning_rate": request.learning_rate,
        "test_size": request.test_size,
        "architecture": effective_arch,
        "pretrained": request.pretrained,
        "task_type": effective_task,
    })

    if not dispatched_redis:
        task = asyncio.create_task(
            _execute_vision_training_job(
                run_id=run_id,
                dataset_id=dataset.id,
                project_id=project_id,
                epochs=request.epochs,
                image_size=request.image_size,
                learning_rate=request.learning_rate,
                test_size=request.test_size,
                architecture=effective_arch,
                pretrained=request.pretrained,
                task_type=effective_task,
            )
        )
        _ACTIVE_TASKS.add(task)
        task.add_done_callback(_ACTIVE_TASKS.discard)

    return _serialize_training_run(run, [])


async def _authorize_vision_deployment(
    deployment_id: str,
    authorization: str,
    db: AsyncSession,
) -> tuple[Deployment, ModelArtifact]:
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid Authorization header format")
    provided_key = authorization.replace("Bearer ", "").strip()

    deployment = await db.get(Deployment, deployment_id)
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found")
    import hmac
    from services import artifact_security

    if not hmac.compare_digest(deployment.api_key or "", provided_key):
        raise HTTPException(status_code=403, detail="Invalid API key")
    if deployment.status != "active":
        raise HTTPException(status_code=409, detail=f"Deployment is {deployment.status}")

    artifact = await db.get(ModelArtifact, deployment.model_artifact_id)
    if not artifact or not artifact.storage_key or artifact.artifact_format != "torch_state":
        raise HTTPException(status_code=400, detail="Deployment is not bound to a Vision PyTorch checkpoint")
    run = await db.get(TrainingRun, artifact.training_run_id)
    try:
        artifact_security.assert_trusted_vision_artifact(artifact, run=run)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return deployment, artifact


@router.post("/predict/{deployment_id}", response_model=dict)
async def predict_vision(
    deployment_id: str,
    request: Request,
    authorization: str = Header(...),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    file: Optional[UploadFile] = File(default=None),
    db: AsyncSession = Depends(get_db),
):
    """
    Run Computer Vision CNN inference from either multipart image upload (`file`)
    or JSON `{"image_base64": "..."}` authenticated via Bearer API key.
    """
    deployment, artifact = await _authorize_vision_deployment(deployment_id, authorization, db)
    project_obj = await db.get(Project, deployment.project_id)
    org_id = project_obj.org_id if project_obj else None

    image_bytes: Optional[bytes] = None
    filename = "image.png"
    if file is not None:
        image_bytes = await upload_security.read_upload_bounded(
            file, max_bytes=_MAX_VISION_IMAGE_BYTES, label="Vision prediction image"
        )
        filename = file.filename or filename
    else:
        try:
            body_bytes = await upload_security.read_request_body_bounded(
                request, max_bytes=int(_MAX_VISION_IMAGE_BYTES * 1.45), label="Vision JSON request"
            )
            import json as _json
            body = _json.loads(body_bytes.decode("utf-8"))
            b64 = str(body.get("image_base64", ""))
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            if len(b64) > int(_MAX_VISION_IMAGE_BYTES * 1.4):
                raise HTTPException(status_code=413, detail="Encoded image payload exceeds 15MB limit")
            if b64:
                image_bytes = base64.b64decode(b64)
                if len(image_bytes) > _MAX_VISION_IMAGE_BYTES:
                    raise HTTPException(status_code=413, detail="Image payload exceeds 15MB limit")
        except HTTPException:
            raise
        except Exception:
            pass

    if not image_bytes:
        raise HTTPException(status_code=422, detail="Provide an image file upload or JSON {'image_base64': '...'}")

    reservation = await quota_service.reserve_quota(
        org_id,
        "predictions",
        quantity=1.0,
        project_id=deployment.project_id,
        idempotency_key=idempotency_key,
    )
    try:
        try:
            from services import cv_service

            loaded = await asyncio.to_thread(_get_cached_vision_model, artifact.storage_key)
            pred_res = await asyncio.to_thread(cv_service.predict_vision_bytes, loaded, image_bytes)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Vision prediction failed: {e}")
    except Exception:
        await quota_service.release_quota(reservation)
        raise

    await quota_service.commit_quota(reservation)
    pred_log_id = str(uuid.uuid4())
    pred_log = PredictionLog(
        id=pred_log_id,
        deployment_id=deployment.id,
        input_json={"filename": filename, "bytes": len(image_bytes)},
        output_json={
            "prediction": pred_res["prediction"],
            "probability": pred_res["confidence"],
            "boxes": pred_res.get("boxes"),
        },
        latency_ms=pred_res["latency_ms"],
    )
    db.add(pred_log)

    new_total, new_avg = await quota_service.record_deployment_prediction_stats(
        db, deployment.id, 1, pred_res["latency_ms"]
    )
    deployment.total_predictions = new_total
    deployment.avg_latency_ms = new_avg

    resp = {
        "deployment_id": deployment.id,
        "prediction_id": pred_log_id,
        "model_version": deployment.version,
        "stage": deployment.stage or "production",
        "prediction": pred_res["prediction"],
        "probability": pred_res["confidence"],
        "probabilities": pred_res["probabilities"],
        "latency_ms": pred_res["latency_ms"],
        "timestamp": utc_now().isoformat(),
    }
    if "boxes" in pred_res:
        resp["boxes"] = pred_res["boxes"]
        resp["image_size"] = pred_res.get("image_size")
    return resp


@router.post("/predict/{deployment_id}/batch", response_model=dict)
async def predict_vision_batch(
    deployment_id: str,
    request: Request,
    authorization: str = Header(...),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    files: Optional[List[UploadFile]] = File(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Run vectorized PyTorch CNN/YOLO micro-batch inference across multipart `files` or JSON `images_base64`."""
    deployment, artifact = await _authorize_vision_deployment(deployment_id, authorization, db)
    project_obj = await db.get(Project, deployment.project_id)
    org_id = project_obj.org_id if project_obj else None

    image_items: List[tuple[str, bytes]] = []
    if files:
        if len(files) > 64:
            raise HTTPException(status_code=422, detail="Batch vision inference accepts at most 64 images")
        total_batch_bytes = 0
        for idx, up in enumerate(files):
            raw = await upload_security.read_upload_bounded(
                up, max_bytes=_MAX_VISION_IMAGE_BYTES, label="Batch image upload"
            )
            total_batch_bytes += len(raw)
            if total_batch_bytes > _MAX_VISION_BATCH_TOTAL_BYTES:
                raise HTTPException(status_code=413, detail="Total batch vision upload exceeds 64MB limit")
            if raw:
                image_items.append((up.filename or f"image_{idx}.png", raw))
    else:
        try:
            body_bytes = await upload_security.read_request_body_bounded(
                request, max_bytes=int(_MAX_VISION_BATCH_TOTAL_BYTES * 1.4), label="Batch vision JSON request"
            )
            import json as _json
            body = _json.loads(body_bytes.decode("utf-8"))
            raw_list = body.get("images_base64") or []
            if len(raw_list) > 64:
                raise HTTPException(status_code=422, detail="Batch vision inference accepts at most 64 images")
            total_batch_bytes = 0
            for idx, item in enumerate(raw_list):
                b64 = str(item)
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                if len(b64) > int(_MAX_VISION_IMAGE_BYTES * 1.4):
                    raise HTTPException(status_code=413, detail="Encoded batch image exceeds 15MB limit")
                if b64:
                    raw = base64.b64decode(b64)
                    if len(raw) > _MAX_VISION_IMAGE_BYTES:
                        raise HTTPException(status_code=413, detail="Batch image exceeds 15MB limit")
                    total_batch_bytes += len(raw)
                    if total_batch_bytes > _MAX_VISION_BATCH_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail="Total batch vision upload exceeds 64MB limit")
                    image_items.append((f"image_{idx}.png", raw))
        except HTTPException:
            raise
        except Exception:
            pass

    if not image_items or len(image_items) > 64:
        raise HTTPException(
            status_code=422,
            detail="Provide between 1 and 64 images via multipart `files` or JSON `{'images_base64': [...]}`",
        )

    count = len(image_items)
    reservation = await quota_service.reserve_quota(
        org_id,
        "predictions",
        quantity=float(count),
        project_id=deployment.project_id,
        idempotency_key=idempotency_key,
    )
    try:
        try:
            from services import cv_service

            loaded = await asyncio.to_thread(_get_cached_vision_model, artifact.storage_key)
            batch_res = await asyncio.to_thread(
                cv_service.predict_vision_batch,
                loaded,
                [raw for _, raw in image_items],
            )
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Batch vision prediction failed: {e}")
    except Exception:
        await quota_service.release_quota(reservation)
        raise

    await quota_service.commit_quota(reservation)
    per_item_latency = batch_res["per_item_latency_ms"]
    results = []
    for idx, ((fname, raw), pred_item) in enumerate(zip(image_items, batch_res["items"])):
        pred_log_id = str(uuid.uuid4())
        db.add(
            PredictionLog(
                id=pred_log_id,
                deployment_id=deployment.id,
                input_json={"filename": fname, "bytes": len(raw), "batch_index": idx, "batch_size": count},
                output_json={
                    "prediction": pred_item["prediction"],
                    "probability": pred_item["confidence"],
                    "boxes": pred_item.get("boxes"),
                },
                latency_ms=per_item_latency,
            )
        )
        entry = {
            "index": idx,
            "prediction_id": pred_log_id,
            "filename": fname,
            "prediction": pred_item["prediction"],
            "probability": pred_item["confidence"],
            "probabilities": pred_item["probabilities"],
        }
        if "boxes" in pred_item:
            entry["boxes"] = pred_item["boxes"]
            entry["image_size"] = pred_item.get("image_size")
        results.append(entry)

    new_total, new_avg = await quota_service.record_deployment_prediction_stats(
        db, deployment.id, count, per_item_latency * count
    )
    deployment.total_predictions = new_total
    deployment.avg_latency_ms = new_avg

    return {
        "deployment_id": deployment.id,
        "model_version": deployment.version,
        "stage": deployment.stage or "production",
        "count": count,
        "batch_latency_ms": batch_res["batch_latency_ms"],
        "per_item_latency_ms": per_item_latency,
        "predictions": results,
        "timestamp": utc_now().isoformat(),
    }
