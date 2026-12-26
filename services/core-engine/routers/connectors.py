"""
AutoSage Core Engine — External Data Connectors Router (Task 3.3)
"""

import asyncio
import io
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import DataConnection, Dataset, Project, User, utc_now
from schemas import (
    DataConnectionCreateRequest,
    DataConnectionImportRequest,
    DataConnectionPreviewRequest,
)
from services import auth_service, connector_service, data_service, quota_service
from services.async_utils import df_to_parquet_bytes
from services.http_safety import redact_sensitive_text, safe_internal_error_detail
import storage as s3

router = APIRouter(prefix="/api/v1", tags=["Data Connectors"])


def _serialize_connection(conn: DataConnection) -> dict:
    try:
        cfg = connector_service.decrypt_connection_config(conn.encrypted_config)
        redacted = connector_service.redact_connection_config(cfg)
    except Exception:
        redacted = {}
    return {
        "id": conn.id,
        "projectId": conn.project_id,
        "name": conn.name,
        "connectorType": conn.connector_type,
        "config": redacted,
        "lastStatus": conn.last_status,
        "lastTestedAt": conn.last_tested_at.isoformat() if conn.last_tested_at else None,
        "createdAt": conn.created_at.isoformat() if conn.created_at else None,
    }


@router.get("/projects/{project_id}/connectors", response_model=list)
async def list_connectors(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
    res = await db.execute(
        select(DataConnection).where(DataConnection.project_id == project_id).order_by(DataConnection.created_at.desc())
    )
    return [_serialize_connection(c) for c in res.scalars().all()]


@router.post("/projects/{project_id}/connectors", response_model=dict)
async def create_connector(
    project_id: str,
    request: DataConnectionCreateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    try:
        connector_service.validate_connector_network_config(request.connector_type, request.config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))

    test_res = None
    if request.test_before_save:
        test_res = await asyncio.to_thread(
            connector_service.test_connection, request.connector_type, request.config
        )
        if not test_res["ok"]:
            raise HTTPException(status_code=400, detail=f"Connection test failed: {redact_sensitive_text(test_res['message'])}")

    encrypted = connector_service.encrypt_connection_config(request.config)
    conn = DataConnection(
        id=str(uuid.uuid4()),
        project_id=project_id,
        org_id=project.org_id,
        name=request.name.strip(),
        connector_type=request.connector_type,
        encrypted_config=encrypted,
        last_tested_at=utc_now() if test_res else None,
        last_status="connected" if (test_res and test_res["ok"]) else "saved",
        created_at=utc_now(),
    )
    db.add(conn)
    await db.flush()
    return {"connection": _serialize_connection(conn), "test": test_res}


@router.post("/connectors/{connection_id}/test", response_model=dict)
async def test_existing_connector(
    connection_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    conn = await db.get(DataConnection, connection_id)
    if not conn:
        raise HTTPException(status_code=404, detail="Data connection not found")
    project = await db.get(Project, conn.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    cfg = connector_service.decrypt_connection_config(conn.encrypted_config)
    res = await asyncio.to_thread(connector_service.test_connection, conn.connector_type, cfg)
    conn.last_tested_at = utc_now()
    conn.last_status = "connected" if res["ok"] else f"error: {redact_sensitive_text(res['message'])}"
    await db.flush()
    return res


@router.get("/connectors/{connection_id}/tables", response_model=dict)
async def list_connector_tables(
    connection_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    conn = await db.get(DataConnection, connection_id)
    if not conn:
        raise HTTPException(status_code=404, detail="Data connection not found")
    project = await db.get(Project, conn.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    cfg = connector_service.decrypt_connection_config(conn.encrypted_config)
    try:
        tables = await asyncio.to_thread(connector_service.list_tables, conn.connector_type, cfg)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Failed to list connector tables", e))
    return {"tables": tables}


@router.post("/connectors/{connection_id}/preview", response_model=dict)
async def preview_connector_query(
    connection_id: str,
    request: DataConnectionPreviewRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    conn = await db.get(DataConnection, connection_id)
    if not conn:
        raise HTTPException(status_code=404, detail="Data connection not found")
    project = await db.get(Project, conn.project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    cfg = connector_service.decrypt_connection_config(conn.encrypted_config)
    try:
        return await asyncio.to_thread(
            connector_service.preview_query, conn.connector_type, cfg, request.sql_or_table, request.limit
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Connector query preview failed", e))


@router.post("/connectors/{connection_id}/import", response_model=dict)
async def import_connector_snapshot(
    connection_id: str,
    request: DataConnectionImportRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Snapshot a table/SQL query or remote source into a Parquet Dataset inside the Project."""
    conn = await db.get(DataConnection, connection_id)
    if not conn:
        raise HTTPException(status_code=404, detail="Data connection not found")
    project = await db.get(Project, conn.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    cfg = connector_service.decrypt_connection_config(conn.encrypted_config)
    try:
        df = await asyncio.to_thread(
            connector_service.snapshot_to_polars, conn.connector_type, cfg, request.sql_or_table
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Connector snapshot import failed", e))

    parquet_bytes = await asyncio.to_thread(df_to_parquet_bytes, df)
    await quota_service.enforce_quota(db, project.org_id, "csv_size", file_size_bytes=len(parquet_bytes))

    dataset_id = str(uuid.uuid4())
    ds_name = (request.dataset_name or "").strip() or f"{conn.name} Snapshot"
    storage_key = f"projects/{project.id}/datasets/{dataset_id}/raw.parquet"
    await asyncio.to_thread(s3.upload_file, parquet_bytes, settings.S3_BUCKET_DATASETS, storage_key)

    profile = await asyncio.to_thread(data_service.profile_dataframe, df)
    dataset = Dataset(
        id=dataset_id,
        project_id=project.id,
        name=ds_name,
        original_filename=f"{ds_name}.parquet",
        format="parquet",
        stage="raw",
        modality="tabular",
        file_size_bytes=len(parquet_bytes),
        row_count=df.height,
        col_count=df.width,
        storage_key=storage_key,
        profile_json=profile,
        metadata_json={
            "connectorId": conn.id,
            "connectorType": conn.connector_type,
            "sourceQuery": request.sql_or_table,
        },
        created_at=utc_now(),
    )
    db.add(dataset)
    project.updated_at = utc_now()
    await quota_service.record_usage(db, project.org_id, "rows_ingested", df.height, project_id=project.id)
    await db.flush()

    return {
        "dataset": {
            "id": dataset.id,
            "project_id": dataset.project_id,
            "name": dataset.name,
            "original_filename": dataset.original_filename,
            "format": dataset.format,
            "stage": dataset.stage,
            "modality": dataset.modality,
            "file_size_bytes": dataset.file_size_bytes,
            "row_count": dataset.row_count,
            "col_count": dataset.col_count,
            "created_at": dataset.created_at.isoformat(),
        },
        "profile": profile,
    }


@router.delete("/connectors/{connection_id}", response_model=dict)
async def delete_connector(
    connection_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    conn = await db.get(DataConnection, connection_id)
    if not conn:
        raise HTTPException(status_code=404, detail="Data connection not found")
    project = await db.get(Project, conn.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await db.delete(conn)
    await db.flush()
    return {"deleted": True, "id": connection_id}

