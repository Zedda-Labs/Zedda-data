"""
AutoSage Core Engine — BI Analytics, Multi-Table Joins & Dashboard Persistence Router
"""

import asyncio
import io
import uuid

from typing import Optional
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database import get_db
from models.orm_models import Project, Dataset, BIDashboard, User, utc_now
from schemas import BIQueryRequest, DatasetJoinRequest, BIDashboardSaveRequest
from routers.datasets import _load_dataset_df
from services import auth_service, bi_service, data_service, quota_service
from services.async_utils import df_to_parquet_bytes
from services.http_safety import redact_sensitive_text, safe_internal_error_detail
from config import settings
import storage as s3

router = APIRouter(prefix="/api/v1", tags=["BI & Analytics"])


@router.post("/datasets/{dataset_id}/bi-query", response_model=dict)
async def run_bi_query(
    dataset_id: str,
    request: BIQueryRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Run an interactive filtered group-by / aggregation query via DuckDB."""
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    project = await db.get(Project, dataset.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
    reservation = await quota_service.reserve_quota(
        project.org_id if project else None,
        "bi_queries",
        quantity=1.0,
        project_id=project.id if project else None,
    )

    try:
        df = await _load_dataset_df(dataset)
        result = await asyncio.to_thread(bi_service.execute_bi_query, df, request.model_dump())
    except ValueError as e:
        await quota_service.release_quota(reservation)
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except HTTPException:
        await quota_service.release_quota(reservation)
        raise
    except Exception as e:
        await quota_service.release_quota(reservation)
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("BI query failed", e))
    await quota_service.commit_quota(reservation)
    return result


@router.post("/projects/{project_id}/datasets/join", response_model=dict)
async def join_project_datasets(
    project_id: str,
    request: DatasetJoinRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Join two datasets belonging to the same project and save + profile the joined table."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    left_ds = await db.get(Dataset, request.left_dataset_id)
    right_ds = await db.get(Dataset, request.right_dataset_id)
    if not left_ds or left_ds.project_id != project_id:
        raise HTTPException(status_code=404, detail="Left dataset not found in project")
    if not right_ds or right_ds.project_id != project_id:
        raise HTTPException(status_code=404, detail="Right dataset not found in project")

    left_df = await _load_dataset_df(left_ds)
    right_df = await _load_dataset_df(right_ds)

    try:
        joined_df = await asyncio.to_thread(
            bi_service.join_dataframes,
            left_df,
            right_df,
            request.left_key,
            request.right_key,
            request.join_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Dataset join failed", e))

    profile = await asyncio.to_thread(data_service.profile_dataframe, joined_df)
    joined_id = str(uuid.uuid4())
    joined_name = (request.output_name or "").strip() or f"{left_ds.name} ⋈ {right_ds.name}"
    storage_key = f"projects/{project_id}/datasets/{joined_id}/joined.parquet"

    raw_parquet = await asyncio.to_thread(df_to_parquet_bytes, joined_df)
    await asyncio.to_thread(s3.upload_file, raw_parquet, settings.S3_BUCKET_DATASETS, storage_key)

    ds_record = Dataset(
        id=joined_id,
        project_id=project_id,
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
        metadata_json={
            "join": {
                "leftDatasetId": left_ds.id,
                "rightDatasetId": right_ds.id,
                "leftKey": request.left_key,
                "rightKey": request.right_key,
                "joinType": request.join_type,
            }
        },
        created_at=utc_now(),
    )
    db.add(ds_record)
    project.updated_at = utc_now()
    await db.flush()

    return {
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


@router.get("/projects/{project_id}/dashboards", response_model=list)
async def list_bi_dashboards(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
    res = await db.execute(
        select(BIDashboard).where(BIDashboard.project_id == project_id).order_by(BIDashboard.updated_at.desc())
    )
    return [
        {
            "id": d.id,
            "projectId": d.project_id,
            "name": d.name,
            "description": d.description,
            "layout": d.layout_json,
            "updatedAt": d.updated_at.isoformat() if d.updated_at else None,
        }
        for d in res.scalars().all()
    ]


@router.post("/projects/{project_id}/dashboards", response_model=dict)
async def save_bi_dashboard(
    project_id: str,
    request: BIDashboardSaveRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    dash = await db.get(BIDashboard, request.id) if request.id else None
    if dash and dash.project_id != project_id:
        raise HTTPException(status_code=404, detail="Dashboard not found in project")

    if dash:
        dash.name = request.name.strip()
        dash.description = request.description
        dash.layout_json = request.layout
        dash.updated_at = utc_now()
    else:
        dash = BIDashboard(
            id=request.id or str(uuid.uuid4()),
            project_id=project_id,
            name=request.name.strip(),
            description=request.description,
            layout_json=request.layout,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        db.add(dash)

    project.updated_at = utc_now()
    await db.flush()
    return {
        "id": dash.id,
        "projectId": dash.project_id,
        "name": dash.name,
        "description": dash.description,
        "layout": dash.layout_json,
        "updatedAt": dash.updated_at.isoformat() if dash.updated_at else None,
    }


@router.delete("/dashboards/{dashboard_id}", response_model=dict)
async def delete_bi_dashboard(
    dashboard_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    dash = await db.get(BIDashboard, dashboard_id)
    if not dash:
        raise HTTPException(status_code=404, detail="Dashboard not found")
    project = await db.get(Project, dash.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await db.delete(dash)
    await db.flush()
    return {"deleted": True, "id": dashboard_id}
