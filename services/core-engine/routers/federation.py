"""
AutoSage Core Engine — Live Cross-DB Federation Router (Phase C)
Exposes available datasets + saved DataConnections and compiles multi-engine joins
via DuckDB ATTACH (`postgres`, `mysql`, `sqlite`, `s3_parquet`, `mongodb`, `parquet`) + `sqlglot`.
"""

import asyncio
import io
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import DataConnection, Dataset, Project, User, utc_now
from routers.datasets import _load_dataset_df
from schemas import FederatedJoinCompileRequest
from services import (
    auth_service,
    connector_service,
    data_service,
    federation_service,
    quota_service,
    visual_sql_service,
)
from services.async_utils import df_to_parquet_bytes
from services.http_safety import redact_sensitive_text, safe_internal_error_detail
import storage as s3

router = APIRouter(prefix="/api/v1", tags=["Cross-DB Federation"])


@router.get("/projects/{project_id}/federation/sources", response_model=dict)
async def list_federation_sources(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return project datasets alongside saved encrypted external database connections for Visual Federation."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    ds_rows = (
        await db.execute(
            select(Dataset)
            .where(Dataset.project_id == project_id)
            .where(Dataset.modality == "tabular")
            .order_by(Dataset.created_at.asc())
        )
    ).scalars().all()

    conn_rows = (
        await db.execute(
            select(DataConnection)
            .where(DataConnection.project_id == project_id)
            .order_by(DataConnection.created_at.desc())
        )
    ).scalars().all()

    return {
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "stage": d.stage,
                "rowCount": d.row_count or 0,
                "columns": [c["name"] for c in ((d.profile_json or {}).get("columns") or [])],
            }
            for d in ds_rows
        ],
        "connections": [
            {
                "id": c.id,
                "name": c.name,
                "connectorType": c.connector_type,
                "lastStatus": c.last_status,
            }
            for c in conn_rows
        ],
    }


@router.post("/federation/query", response_model=dict)
async def run_federated_join_query(
    request: FederatedJoinCompileRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Compile and execute a live cross-DB SQL join across Datasets and external DataConnections."""
    project = await db.get(Project, request.project_id)
    auth_service.enforce_project_access(project, user, require_write=not request.dry_run)

    node_specs: List[Dict[str, Any]] = []
    graph_nodes: List[Dict[str, Any]] = []
    used_aliases: set[str] = set()
    provenance_sources: List[Dict[str, Any]] = []

    for idx, node in enumerate(request.nodes):
        alias = visual_sql_service._safe_alias(node.alias, f"t{idx + 1}")
        if alias in used_aliases:
            alias = f"{alias}_{idx + 1}"
        used_aliases.add(alias)

        if node.source_type == "dataset":
            if not node.dataset_id:
                raise HTTPException(status_code=422, detail="Dataset federation node requires dataset_id")
            ds = await db.get(Dataset, node.dataset_id)
            if not ds or ds.project_id != request.project_id:
                raise HTTPException(status_code=404, detail=f"Dataset '{node.dataset_id}' not found in project")
            df = await _load_dataset_df(ds)
            node_specs.append({"kind": "dataset", "alias": alias, "dataframe": df})
            provenance_sources.append({"source_type": "dataset", "id": ds.id, "name": ds.name, "alias": alias})
        else:
            if not node.connection_id:
                raise HTTPException(status_code=422, detail="Connection federation node requires connection_id")
            conn = await db.get(DataConnection, node.connection_id)
            if not conn or conn.project_id != request.project_id:
                raise HTTPException(status_code=404, detail=f"Data connection '{node.connection_id}' not found in project")
            cfg = connector_service.decrypt_connection_config(conn.encrypted_config)
            node_specs.append({
                "kind": "connection",
                "alias": alias,
                "connector_type": conn.connector_type,
                "config": cfg,
                "table_name": node.table_name or "",
            })
            provenance_sources.append({
                "source_type": "connection",
                "id": conn.id,
                "connector_type": conn.connector_type,
                "name": conn.name,
                "table_name": node.table_name or "",
                "alias": alias,
            })

        graph_nodes.append({
            "alias": alias,
            "selected_columns": node.selected_columns,
        })

    graph_dict = {
        "nodes": graph_nodes,
        "edges": [e.model_dump() for e in request.edges],
        "filters": [f.model_dump() for f in request.filters],
        "computed_columns": [c.model_dump() for c in request.computed_columns],
    }

    try:
        res = await asyncio.to_thread(
            federation_service.execute_federated_join,
            node_specs,
            graph_dict,
            preview_limit=request.preview_limit if request.dry_run else None,
            source_row_limit=request.source_row_limit,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=redact_sensitive_text(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_internal_error_detail("Federated query execution failed", e))

    if request.dry_run:
        return {
            "sql": res["sql"],
            "columns": res["columns"],
            "rows": res["rows"],
            "row_count": res["row_count"],
            "execution_modes": res["execution_modes"],
            "latency_ms": res["latency_ms"],
            "dry_run": True,
        }

    joined_df = res["dataframe"]
    raw_parquet = await asyncio.to_thread(df_to_parquet_bytes, joined_df)
    await quota_service.enforce_quota(db, project.org_id, "csv_size", file_size_bytes=len(raw_parquet))

    profile = await asyncio.to_thread(data_service.profile_dataframe, joined_df)
    joined_id = str(uuid.uuid4())
    joined_name = (request.output_name or "").strip() or f"Federated Join ({len(node_specs)} sources)"
    storage_key = f"projects/{request.project_id}/datasets/{joined_id}/federated_joined.parquet"
    await asyncio.to_thread(s3.upload_file, raw_parquet, settings.S3_BUCKET_DATASETS, storage_key)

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
        metadata_json={
            "federated_join": {
                "sql": res["sql"],
                "executionModes": res["execution_modes"],
                "sources": provenance_sources,
            }
        },
        created_at=utc_now(),
    )
    db.add(ds_record)
    project.updated_at = utc_now()
    await quota_service.record_usage(db, project.org_id, "rows_ingested", joined_df.height, project_id=project.id)
    await db.flush()

    return {
        "sql": res["sql"],
        "execution_modes": res["execution_modes"],
        "latency_ms": res["latency_ms"],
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
