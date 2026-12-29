"""
AutoSage Core Engine — Dataset Router
Handles multipart file uploads, profiling, cleaning, and data preview via DuckDB + Polars.
"""

import uuid
import io
import asyncio
import os
import time
from typing import List, Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, BackgroundTasks, Form, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import Dataset, Project, User, utc_now
from schemas import (
    DatasetResponse, ProfileResponse, DataPreviewResponse,
    ApproveTypeConversionsRequest, ApproveTypeConversionsResponse,
    CleaningRequest, CleaningResponse,
    FeatureEngineeringRequest, FeatureEngineeringResponse,
    VisualJoinCompileRequest,
)
from services import auth_service, cache_service, data_service, feature_service, quota_service, visual_sql_service
from services.async_utils import df_to_csv_bytes, df_to_parquet_bytes, read_parquet_bytes
from services.http_safety import build_content_disposition, redact_sensitive_text, safe_internal_error_detail
from config import settings
import storage as s3

router = APIRouter(prefix="/api/v1/datasets", tags=["Datasets"])

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl"}
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500MB


@router.post("/upload", response_model=DatasetResponse)
async def upload_dataset(
    project_id: str = Form(...),
    file: UploadFile = File(...),
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a dataset file (CSV, Excel, Parquet, or JSON) for a project.
    The file is:
    1. Parsed into a Polars DataFrame for validation
    2. Stored as Parquet in S3/MinIO for efficient retrieval
    3. A Dataset record is created in PostgreSQL
    """
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
    auth_service.enforce_project_access(project, user, require_write=True)

    # Validate extension
    filename = file.filename or "upload"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Stream uploaded bytes directly to a temporary file on disk (keeping plan & 500MB limits)
    import tempfile
    from services import upload_security

    max_read_bytes = MAX_FILE_SIZE_BYTES
    if project.org_id:
        plan = await quota_service.get_org_plan(db, project.org_id)
        max_read_bytes = min(MAX_FILE_SIZE_BYTES, max(1, int(plan.max_csv_size_mb)) * 1024 * 1024)

    upload_tmp_path = None
    parquet_tmp_path = None
    try:
        try:
            upload_tmp_path, file_size = await upload_security.stream_upload_to_tempfile(
                file,
                max_bytes=max_read_bytes,
                suffix=ext,
                label=f"Dataset '{filename}'",
            )
        except HTTPException as exc:
            if exc.status_code == 413 and project.org_id and max_read_bytes < MAX_FILE_SIZE_BYTES:
                await quota_service.enforce_quota(
                    db, project.org_id, "csv_size", file_size_bytes=max_read_bytes + 1
                )
            raise

        await quota_service.enforce_quota(db, project.org_id, "csv_size", file_size_bytes=file_size)
        if file_size > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file_size / 1024 / 1024:.1f}MB (max 500MB)"
            )

        # Parse from disk path to Polars DataFrame without keeping duplicate raw bytes in RAM
        try:
            df = await asyncio.to_thread(data_service.load_to_polars_from_path, upload_tmp_path, filename)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to parse file: {redact_sensitive_text(e)}")

        n_rows, n_cols = df.shape
        fmt = data_service.detect_format(filename)

        # Write Parquet directly to disk and stream to storage (no BytesIO/getvalue RAM copies)
        dataset_id = str(uuid.uuid4())
        storage_key = f"projects/{project_id}/datasets/{dataset_id}/raw.parquet"

        try:
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as pq_tmp:
                parquet_tmp_path = pq_tmp.name
            await asyncio.to_thread(df.write_parquet, parquet_tmp_path)
            await asyncio.to_thread(
                s3.upload_local_file,
                parquet_tmp_path,
                settings.S3_BUCKET_DATASETS,
                storage_key,
                "application/octet-stream",
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=safe_internal_error_detail("Failed to persist dataset to storage", e))
    finally:
        for p in (upload_tmp_path, parquet_tmp_path):
            if p is not None and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    # Persist Dataset record in DB
    dataset = Dataset(
        id=dataset_id,
        project_id=project_id,
        name=filename.rsplit(".", 1)[0],
        original_filename=filename,
        format=fmt,
        stage="raw",
        file_size_bytes=file_size,
        row_count=n_rows,
        col_count=n_cols,
        storage_key=storage_key,
    )
    db.add(dataset)
    project.updated_at = utc_now()
    await quota_service.record_usage(db, project.org_id, "rows_ingested", n_rows, project_id=project_id)
    await db.flush()

    return DatasetResponse(
        id=dataset.id,
        project_id=dataset.project_id,
        name=dataset.name,
        original_filename=dataset.original_filename,
        format=dataset.format,
        stage=dataset.stage,
        file_size_bytes=dataset.file_size_bytes,
        row_count=dataset.row_count,
        col_count=dataset.col_count,
        created_at=dataset.created_at,
    )


@router.get("/{dataset_id}/profile", response_model=dict)
async def get_dataset_profile(
    dataset_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Read-only dataset profile endpoint; never mutates Dataset rows or cache state."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    cache_key = dataset.cache_key or cache_service.compute_step_cache_key(
        dataset.project_id,
        "profile",
        cache_service.dataset_fingerprint(dataset),
        {"version": 1},
    )
    if dataset.profile_json:
        return {**dataset.profile_json, "cached": True, "cacheKey": cache_key}

    df = await _load_dataset_df(dataset)
    profile = await asyncio.to_thread(data_service.profile_dataframe, df)
    return {**profile, "cached": False, "cacheKey": cache_key}


@router.post("/{dataset_id}/profile", response_model=dict)
async def profile_dataset(
    dataset_id: str,
    force: bool = Query(default=False),
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Compute and persist a full dataset profile using Polars/DuckDB (content-hash cached unless force=True).
    """
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    cache_key = cache_service.compute_step_cache_key(
        dataset.project_id,
        "profile",
        cache_service.dataset_fingerprint(dataset),
        {"version": 2},
    )
    if not force and dataset.profile_json:
        hit = await cache_service.get_cache_entry(db, cache_key)
        if hit:
            return {**dataset.profile_json, "cached": True, "cacheKey": cache_key}

    t0 = time.perf_counter()
    df = await _load_dataset_df(dataset)
    profile = await asyncio.to_thread(data_service.profile_dataframe, df)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    dataset.profile_json = profile
    dataset.duration_ms = duration_ms
    dataset.cache_key = cache_key
    await cache_service.upsert_cache_entry(
        db,
        cache_key=cache_key,
        project_id=dataset.project_id,
        step_type="profile",
        output_entity_id=dataset.id,
        duration_ms=duration_ms,
    )
    await db.flush()

    return {**profile, "cached": False, "cacheKey": cache_key, "durationMs": duration_ms}


@router.get("/{dataset_id}/preview", response_model=DataPreviewResponse)
async def preview_dataset(
    dataset_id: str,
    stage: Optional[str] = Query(default=None),
    max_rows: int = 50,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return a paginated preview of the dataset (honoring explicit stage selection when supplied)."""
    from sqlalchemy import select as sa_select

    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    target_dataset = dataset
    if stage is not None and stage.strip():
        requested_stage = data_service.normalize_dataset_stage(stage)
        if requested_stage not in data_service.VALID_DATASET_STAGES:
            raise HTTPException(status_code=422, detail=f"Invalid dataset stage: '{stage}'")

        current_stage = data_service.normalize_dataset_stage(dataset.stage)
        if requested_stage != current_stage:
            proj_datasets = (
                await db.execute(
                    sa_select(Dataset)
                    .where(Dataset.project_id == dataset.project_id)
                    .order_by(Dataset.created_at.desc())
                )
            ).scalars().all()
            direct_child = next(
                (
                    d
                    for d in proj_datasets
                    if d.parent_dataset_id == dataset.id
                    and data_service.normalize_dataset_stage(d.stage) == requested_stage
                ),
                None,
            )
            matched = direct_child or next(
                (
                    d
                    for d in proj_datasets
                    if data_service.normalize_dataset_stage(d.stage) == requested_stage
                ),
                None,
            )
            if matched is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"No dataset found for requested stage '{requested_stage}'",
                )
            target_dataset = matched

    df = await _load_dataset_df(target_dataset)
    preview = await asyncio.to_thread(data_service.get_preview, df, min(max_rows, 500))

    return DataPreviewResponse(
        columns=preview["columns"],
        rows=preview["rows"],
        total_rows=preview["total_rows"],
    )


@router.post("/{dataset_id}/clean", response_model=CleaningResponse)
async def clean_dataset(
    dataset_id: str,
    request: CleaningRequest,
    force: bool = Query(default=False),
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Apply a list of cleaning operations to a dataset and save the cleaned version.
    Reuses verified content-hash cache when identical steps already ran unless force=True.
    """
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    steps_dicts = [s.model_dump() for s in request.steps]
    cache_key = cache_service.compute_step_cache_key(
        dataset.project_id,
        "clean",
        cache_service.dataset_fingerprint(dataset),
        {"steps": steps_dicts},
    )

    if not force:
        hit = await cache_service.get_cache_entry(db, cache_key)
        if hit:
            cached_ds = await db.get(Dataset, hit.output_entity_id)
            if (
                cached_ds
                and cached_ds.project_id == dataset.project_id
                and cached_ds.storage_key
                and await asyncio.to_thread(s3.file_exists, settings.S3_BUCKET_DATASETS, cached_ds.storage_key)
            ):
                payload = hit.output_payload_json or {}
                return CleaningResponse(
                    success=True,
                    before_row_count=payload.get("before_row_count", dataset.row_count),
                    after_row_count=cached_ds.row_count,
                    before_col_count=payload.get("before_col_count", dataset.col_count),
                    after_col_count=cached_ds.col_count,
                    before_quality=payload.get("before_quality", 0.0),
                    after_quality=payload.get("after_quality", (cached_ds.profile_json or {}).get("qualityScore", 0.0)),
                    log=(cached_ds.cleaning_log_json or {}).get("log", []),
                    clean_dataset_id=cached_ds.id,
                    cached=True,
                    cache_key=cache_key,
                    duration_ms=0.0,
                    profile=cached_ds.profile_json,
                )
            await cache_service.invalidate_cache_entry(db, cache_key)

    t0 = time.perf_counter()
    df = await _load_dataset_df(dataset)
    profile_before = dataset.profile_json or await asyncio.to_thread(data_service.profile_dataframe, df)

    try:
        cleaned_df, log = await asyncio.to_thread(
            data_service.apply_cleaning_steps, df, steps_dicts
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    profile_after = await asyncio.to_thread(data_service.profile_dataframe, cleaned_df)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Save cleaned Parquet to unified storage (S3 or storage.py local fallback)
    clean_id = str(uuid.uuid4())
    clean_key = f"projects/{dataset.project_id}/datasets/{clean_id}/clean.parquet"

    try:
        clean_data = await asyncio.to_thread(df_to_parquet_bytes, cleaned_df)
        await asyncio.to_thread(
            s3.upload_file, clean_data,
            settings.S3_BUCKET_DATASETS, clean_key,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Failed to persist cleaned dataset", e))

    # Create a new Dataset record for the cleaned version
    clean_dataset = Dataset(
        id=clean_id,
        project_id=dataset.project_id,
        name=f"{dataset.name} (cleaned)",
        original_filename=dataset.original_filename,
        format="parquet",
        stage="clean",
        parent_dataset_id=dataset.id,
        duration_ms=duration_ms,
        cache_key=cache_key,
        file_size_bytes=cleaned_df.estimated_size(),
        row_count=cleaned_df.shape[0],
        col_count=cleaned_df.shape[1],
        storage_key=clean_key,
        profile_json=profile_after,
        cleaning_log_json={"steps": steps_dicts, "log": log},
    )
    db.add(clean_dataset)
    await cache_service.upsert_cache_entry(
        db,
        cache_key=cache_key,
        project_id=dataset.project_id,
        step_type="clean",
        output_entity_id=clean_id,
        duration_ms=duration_ms,
        output_payload={
            "before_row_count": profile_before.get("rowCount", 0),
            "before_col_count": profile_before.get("colCount", 0),
            "before_quality": profile_before.get("qualityScore", 0.0),
            "after_quality": profile_after.get("qualityScore", 0.0),
        },
    )
    parent_project = await db.get(Project, dataset.project_id)
    if parent_project:
        parent_project.updated_at = utc_now()
    await db.flush()

    return CleaningResponse(
        success=True,
        before_row_count=profile_before.get("rowCount", 0),
        after_row_count=profile_after.get("rowCount", 0),
        before_col_count=profile_before.get("colCount", 0),
        after_col_count=profile_after.get("colCount", 0),
        before_quality=profile_before.get("qualityScore", 0.0),
        after_quality=profile_after.get("qualityScore", 0.0),
        log=log,
        clean_dataset_id=clean_id,
        cached=False,
        cache_key=cache_key,
        duration_ms=duration_ms,
        profile=profile_after,
    )


@router.post("/{dataset_id}/approve-types", response_model=ApproveTypeConversionsResponse)
async def approve_dataset_type_conversions(
    dataset_id: str,
    request: ApproveTypeConversionsRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Apply user-approved column type conversions strictly without guessing dates or nulling bad values."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    df = await _load_dataset_df(dataset)
    conv_dicts = [c.model_dump() for c in request.conversions]
    t0 = time.perf_counter()
    try:
        typed_df, converted_cols, log = await asyncio.to_thread(
            data_service.apply_approved_type_conversions, df, conv_dicts
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    profile_after = await asyncio.to_thread(data_service.profile_dataframe, typed_df)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    typed_id = str(uuid.uuid4())
    typed_key = f"projects/{dataset.project_id}/datasets/{typed_id}/typed.parquet"
    try:
        buf = io.BytesIO()
        typed_df.write_parquet(buf)
        await asyncio.to_thread(
            s3.upload_file,
            buf.getvalue(),
            settings.S3_BUCKET_DATASETS,
            typed_key,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to persist typed dataset: {str(e)}")

    typed_dataset = Dataset(
        id=typed_id,
        project_id=dataset.project_id,
        name=f"{dataset.name} (typed)",
        original_filename=dataset.original_filename,
        format="parquet",
        stage="typed",
        parent_dataset_id=dataset.id,
        duration_ms=duration_ms,
        file_size_bytes=typed_df.estimated_size(),
        row_count=typed_df.shape[0],
        col_count=typed_df.shape[1],
        storage_key=typed_key,
        profile_json=profile_after,
        cleaning_log_json={"steps": conv_dicts, "log": log},
    )
    db.add(typed_dataset)
    if project:
        project.updated_at = utc_now()
    await db.flush()

    return ApproveTypeConversionsResponse(
        success=True,
        dataset_id=typed_id,
        converted_columns=converted_cols,
        log=log,
        profile=profile_after,
    )


@router.post("/{dataset_id}/features", response_model=FeatureEngineeringResponse)
async def apply_feature_engineering(
    dataset_id: str,
    request: FeatureEngineeringRequest,
    force: bool = Query(default=False),
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Apply real Polars feature engineering transformations with content-hash caching."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    steps_dicts = [s.model_dump() for s in request.steps]
    cache_key = cache_service.compute_step_cache_key(
        dataset.project_id,
        "features",
        cache_service.dataset_fingerprint(dataset),
        {"steps": steps_dicts},
    )

    if not force:
        hit = await cache_service.get_cache_entry(db, cache_key)
        if hit:
            cached_ds = await db.get(Dataset, hit.output_entity_id)
            if (
                cached_ds
                and cached_ds.project_id == dataset.project_id
                and cached_ds.storage_key
                and await asyncio.to_thread(s3.file_exists, settings.S3_BUCKET_DATASETS, cached_ds.storage_key)
            ):
                payload = hit.output_payload_json or {}
                return FeatureEngineeringResponse(
                    success=True,
                    dataset_id=cached_ds.id,
                    before_row_count=payload.get("before_row_count", dataset.row_count),
                    after_row_count=cached_ds.row_count,
                    before_col_count=payload.get("before_col_count", dataset.col_count),
                    after_col_count=cached_ds.col_count,
                    log=(cached_ds.cleaning_log_json or {}).get("log", []),
                    cached=True,
                    cache_key=cache_key,
                    duration_ms=0.0,
                    profile=cached_ds.profile_json,
                )
            await cache_service.invalidate_cache_entry(db, cache_key)

    t0 = time.perf_counter()
    df = await _load_dataset_df(dataset)
    before_rows, before_cols = df.shape
    try:
        featured_df, log = await asyncio.to_thread(
            feature_service.apply_feature_steps, df, steps_dicts
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    profile_after = await asyncio.to_thread(data_service.profile_dataframe, featured_df)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    feat_id = str(uuid.uuid4())
    feat_key = f"projects/{dataset.project_id}/datasets/{feat_id}/features.parquet"
    try:
        feat_data = await asyncio.to_thread(df_to_parquet_bytes, featured_df)
        await asyncio.to_thread(
            s3.upload_file, feat_data,
            settings.S3_BUCKET_DATASETS, feat_key,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Failed to persist feature-engineered dataset", e))

    existing_cleaning_steps = []
    if dataset.cleaning_log_json:
        existing_cleaning_steps = dataset.cleaning_log_json.get("steps", [])
    existing_feature_steps = []
    if dataset.cleaning_log_json:
        existing_feature_steps = dataset.cleaning_log_json.get("feature_steps", [])

    feat_dataset = Dataset(
        id=feat_id,
        project_id=dataset.project_id,
        name=f"{dataset.name} (features)",
        original_filename=dataset.original_filename,
        format="parquet",
        stage="features",
        parent_dataset_id=dataset.id,
        duration_ms=duration_ms,
        cache_key=cache_key,
        file_size_bytes=featured_df.estimated_size(),
        row_count=featured_df.shape[0],
        col_count=featured_df.shape[1],
        storage_key=feat_key,
        profile_json=profile_after,
        cleaning_log_json={
            "steps": existing_cleaning_steps,
            "feature_steps": existing_feature_steps + steps_dicts,
            "log": log,
        },
    )
    db.add(feat_dataset)
    await cache_service.upsert_cache_entry(
        db,
        cache_key=cache_key,
        project_id=dataset.project_id,
        step_type="features",
        output_entity_id=feat_id,
        duration_ms=duration_ms,
        output_payload={"before_row_count": before_rows, "before_col_count": before_cols},
    )
    parent_project = await db.get(Project, dataset.project_id)
    if parent_project:
        parent_project.updated_at = utc_now()
    await db.flush()

    return FeatureEngineeringResponse(
        success=True,
        dataset_id=feat_id,
        before_row_count=before_rows,
        after_row_count=featured_df.shape[0],
        before_col_count=before_cols,
        after_col_count=featured_df.shape[1],
        log=log,
        cached=False,
        cache_key=cache_key,
        duration_ms=duration_ms,
        profile=profile_after,
    )


@router.get("/{dataset_id}/time-series", response_model=dict)
async def get_time_series(
    dataset_id: str,
    date_column: str,
    value_column: str,
    max_points: int = 300,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return chronologically sorted full-dataset time series for Discover charts."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    df = await _load_dataset_df(dataset)
    try:
        return await asyncio.to_thread(
            data_service.compute_time_series,
            df,
            date_column,
            value_column,
            min(max_points, 1000),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/auto-clean-steps")
async def get_auto_clean_steps(
    dataset_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Return Cortex-recommended cleaning steps based on the dataset profile.
    Used by the one-click 'Auto Clean' button in the Cortex panel.
    """
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    profile = dataset.profile_json
    if not profile:
        df = await _load_dataset_df(dataset)
        profile = await asyncio.to_thread(data_service.profile_dataframe, df)

    steps = await asyncio.to_thread(data_service.generate_auto_cleaning_steps, profile)
    return {"steps": steps, "count": len(steps)}


@router.get("/{dataset_id}/download")
async def download_cleaned_dataset(
    dataset_id: str,
    format: str = "csv",
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Download the cleaned dataset as CSV or Parquet."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    df = await _load_dataset_df(dataset)

    if format == "parquet":
        parquet_bytes = await asyncio.to_thread(df_to_parquet_bytes, df)
        buf = io.BytesIO(parquet_bytes)
        media_type = "application/octet-stream"
        disp = build_content_disposition(dataset.name, ext="parquet", fallback="dataset")
    else:
        csv_bytes = await asyncio.to_thread(df_to_csv_bytes, df)
        buf = io.BytesIO(csv_bytes)
        media_type = "text/csv"
        disp = build_content_disposition(dataset.name, ext="csv", fallback="dataset")

    return StreamingResponse(
        buf,
        media_type=media_type,
        headers={"Content-Disposition": disp},
    )


@router.post("/compile-visual-join", response_model=dict)
async def compile_and_run_visual_join(
    request: VisualJoinCompileRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Compile a React Flow multi-table join graph through sqlglot AST validation, preview or materialize Parquet."""
    project = await db.get(Project, request.project_id)
    auth_service.enforce_project_access(project, user, require_write=not request.dry_run)

    dataframes_by_alias: dict[str, object] = {}
    resolved_nodes = []
    source_ids: list[str] = []

    for idx, node in enumerate(request.nodes):
        ds = await db.get(Dataset, node.dataset_id)
        if not ds or ds.project_id != request.project_id:
            raise HTTPException(status_code=404, detail=f"Dataset '{node.dataset_id}' not found in project")
        alias = visual_sql_service._safe_alias(node.alias, f"t{idx + 1}")
        if alias in dataframes_by_alias:
            alias = f"{alias}_{idx + 1}"
        df = await _load_dataset_df(ds)
        dataframes_by_alias[alias] = df
        source_ids.append(ds.id)
        resolved_nodes.append({
            "dataset_id": ds.id,
            "alias": alias,
            "selected_columns": node.selected_columns,
        })

    graph_dict = {
        "nodes": resolved_nodes,
        "edges": [e.model_dump() for e in request.edges],
        "filters": [f.model_dump() for f in request.filters],
        "computed_columns": [c.model_dump() for c in request.computed_columns],
    }

    reservation = await quota_service.reserve_quota(
        project.org_id if project else None,
        "bi_queries",
        quantity=1.0,
        project_id=request.project_id,
    )
    try:
        res = await asyncio.to_thread(
            visual_sql_service.execute_visual_join,
            dataframes_by_alias,
            graph_dict,
            preview_limit=request.preview_limit if request.dry_run else None,
        )
    except ValueError as e:
        await quota_service.release_quota(reservation)
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except Exception as e:
        await quota_service.release_quota(reservation)
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Visual SQL join execution failed", e))
    await quota_service.commit_quota(reservation)

    if request.dry_run:
        return {
            "sql": res["sql"],
            "columns": res["columns"],
            "rows": res["rows"],
            "row_count": res["row_count"],
            "dry_run": True,
        }

    joined_df = res["dataframe"]
    profile = await asyncio.to_thread(data_service.profile_dataframe, joined_df)
    joined_id = str(uuid.uuid4())
    joined_name = (request.output_name or "").strip() or f"Visual Join ({len(resolved_nodes)} tables)"
    storage_key = f"projects/{request.project_id}/datasets/{joined_id}/visual_joined.parquet"

    raw_parquet = await asyncio.to_thread(df_to_parquet_bytes, joined_df)
    await quota_service.enforce_quota(
        db, project.org_id if project else None, "csv_size", file_size_bytes=len(raw_parquet)
    )
    await asyncio.to_thread(s3.upload_file, raw_parquet, settings.S3_BUCKET_DATASETS, storage_key)
    if project and project.org_id:
        await quota_service.record_usage(
            db, project.org_id, "rows_ingested", joined_df.height, project_id=project.id
        )

    ds_record = Dataset(
        id=joined_id,
        project_id=request.project_id,
        name=joined_name,
        original_filename=f"{joined_name}.parquet",
        format="parquet",
        stage="joined",
        modality="tabular",
        file_size_bytes=len(raw_parquet),
        row_count=joined_df.height,
        col_count=joined_df.width,
        storage_key=storage_key,
        profile_json=profile,
        metadata_json={"visual_join": {"sql": res["sql"], "sourceDatasetIds": source_ids}},
        created_at=utc_now(),
    )
    db.add(ds_record)
    project.updated_at = utc_now()
    await db.flush()

    return {
        "sql": res["sql"],
        "dry_run": False,
        "dataset": {
            "id": ds_record.id,
            "project_id": ds_record.project_id,
            "name": ds_record.name,
            "original_filename": ds_record.original_filename,
            "format": ds_record.format,
            "stage": ds_record.stage,
            "modality": ds_record.modality,
            "row_count": ds_record.row_count,
            "col_count": ds_record.col_count,
            "created_at": ds_record.created_at.isoformat(),
        },
        "profile": profile,
    }


# ============================================================
# HELPER
# ============================================================

async def _load_dataset_df(dataset: Dataset):
    """Load a Dataset from unified S3/MinIO or storage.py local fallback into a Polars DataFrame."""
    import polars as pl

    if not dataset.storage_key:
        raise HTTPException(
            status_code=404,
            detail="Dataset file not found in storage. Please re-upload the dataset."
        )

    try:
        raw_bytes = await asyncio.to_thread(
            s3.download_file,
            settings.S3_BUCKET_DATASETS,
            dataset.storage_key,
        )
        if dataset.storage_key.endswith(".parquet"):
            return await asyncio.to_thread(read_parquet_bytes, raw_bytes)
        return await asyncio.to_thread(data_service.load_to_polars, raw_bytes, dataset.original_filename)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Dataset file missing in storage: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset from storage: {e}")
