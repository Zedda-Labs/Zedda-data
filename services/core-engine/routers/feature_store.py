"""
AutoSage Core Engine — Online Feature Store Router (Phase C)
Manages OnlineFeatureView definitions, Redis sync/warmup, and sub-5ms entity feature lookups.
"""

import asyncio
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import Dataset, OnlineFeatureView, Project, User, utc_now
from routers.datasets import _load_dataset_df
from schemas import OnlineFeatureViewCreateRequest
from services import auth_service, feature_store_service

router = APIRouter(prefix="/api/v1", tags=["Online Feature Store"])


def _serialize_feature_view(fv: OnlineFeatureView) -> dict:
    return {
        "id": fv.id,
        "projectId": fv.project_id,
        "orgId": fv.org_id,
        "name": fv.name,
        "sourceType": fv.source_type,
        "sourceId": fv.source_id,
        "entityKey": fv.entity_key,
        "featureColumns": fv.feature_columns_json or [],
        "ttlSeconds": fv.ttl_seconds,
        "rowCount": fv.row_count or 0,
        "backendMode": fv.backend_mode,
        "lastSyncMs": fv.last_sync_ms or 0.0,
        "lastSyncedAt": fv.last_synced_at.isoformat() if fv.last_synced_at else None,
        "createdAt": fv.created_at.isoformat() if fv.created_at else None,
    }


@router.get("/projects/{project_id}/feature-views", response_model=dict)
async def list_feature_views(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    rows = (
        await db.execute(
            select(OnlineFeatureView)
            .where(OnlineFeatureView.project_id == project_id)
            .order_by(OnlineFeatureView.created_at.desc())
        )
    ).scalars().all()
    health = await feature_store_service.afeature_store_health()
    return {
        "health": health,
        "featureViews": [_serialize_feature_view(r) for r in rows],
    }


@router.post("/projects/{project_id}/feature-views", response_model=dict)
async def create_and_sync_feature_view(
    project_id: str,
    request: OnlineFeatureViewCreateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    ds = await db.get(Dataset, request.dataset_id)
    if not ds or ds.project_id != project_id:
        raise HTTPException(status_code=404, detail="Dataset not found in project")

    df = await _load_dataset_df(ds)
    fv_id = str(uuid.uuid4())
    try:
        sync_res = await asyncio.to_thread(
            feature_store_service.sync_dataframe_to_feature_store,
            fv_id,
            df,
            entity_key=request.entity_key,
            feature_columns=request.feature_columns,
            ttl_seconds=request.ttl_seconds,
            max_rows=request.max_rows,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    fv = OnlineFeatureView(
        id=fv_id,
        project_id=project_id,
        org_id=project.org_id,
        name=request.name.strip(),
        source_type="dataset",
        source_id=ds.id,
        entity_key=request.entity_key,
        feature_columns_json=sync_res["feature_columns"],
        ttl_seconds=sync_res["ttl_seconds"],
        row_count=sync_res["synced_rows"],
        backend_mode=sync_res["backend"],
        last_sync_ms=sync_res["sync_latency_ms"],
        last_synced_at=utc_now(),
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    db.add(fv)
    await db.flush()
    return {"featureView": _serialize_feature_view(fv), "sync": sync_res}


@router.post("/feature-views/{view_id}/sync", response_model=dict)
async def resync_feature_view(
    view_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    fv = await db.get(OnlineFeatureView, view_id)
    if not fv:
        raise HTTPException(status_code=404, detail="Feature view not found")
    project = await db.get(Project, fv.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    ds = await db.get(Dataset, fv.source_id)
    if not ds or ds.project_id != fv.project_id:
        raise HTTPException(status_code=404, detail="Source dataset not found")

    df = await _load_dataset_df(ds)
    try:
        sync_res = await asyncio.to_thread(
            feature_store_service.sync_dataframe_to_feature_store,
            fv.id,
            df,
            entity_key=fv.entity_key,
            feature_columns=fv.feature_columns_json,
            ttl_seconds=fv.ttl_seconds or 86400,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    fv.row_count = sync_res["synced_rows"]
    fv.backend_mode = sync_res["backend"]
    fv.last_sync_ms = sync_res["sync_latency_ms"]
    fv.last_synced_at = utc_now()
    await db.flush()
    return {"featureView": _serialize_feature_view(fv), "sync": sync_res}


@router.get("/feature-views/{view_id}/entities/{entity_id}", response_model=dict)
async def lookup_entity_features(
    view_id: str,
    entity_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    user, token_dep = await auth_service.resolve_deployment_or_user(request, db)
    fv = await db.get(OnlineFeatureView, view_id)
    if not fv:
        raise HTTPException(status_code=404, detail="Feature view not found")

    if token_dep is not None:
        if token_dep.project_id != fv.project_id:
            raise HTTPException(status_code=403, detail="Deployment key cannot access another project's feature view")
    else:
        project = await db.get(Project, fv.project_id)
        auth_service.enforce_project_access(project, user, require_write=False)

    lookup = await feature_store_service.aget_entity_features(fv.id, entity_id)
    return {
        "featureViewId": fv.id,
        "entityKey": fv.entity_key,
        "entityId": entity_id,
        **lookup,
    }


@router.delete("/feature-views/{view_id}", response_model=dict)
async def delete_feature_view(
    view_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    fv = await db.get(OnlineFeatureView, view_id)
    if not fv:
        raise HTTPException(status_code=404, detail="Feature view not found")
    project = await db.get(Project, fv.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    removed_keys = await asyncio.to_thread(feature_store_service.purge_feature_view, fv.id)
    await db.delete(fv)
    await db.flush()
    return {"deleted": True, "id": view_id, "purgedKeys": removed_keys}
