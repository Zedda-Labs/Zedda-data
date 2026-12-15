"""
AutoSage Core Engine — Alert Channels Router (Phase A)
Manages Slack, Discord, and Webhook notification destinations for Drift and LLM Budget events.
"""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import AlertChannel, Project, User, utc_now
from schemas import AlertChannelCreateRequest
from services import alert_service, auth_service

router = APIRouter(prefix="/api/v1/alerts", tags=["Alerts & Notifications"])


def _serialize_channel(ch: AlertChannel) -> dict:
    try:
        raw_url = auth_service.decrypt_secret(ch.encrypted_url)
        masked_url = alert_service.redact_webhook_url(raw_url)
    except Exception:
        masked_url = "https://***"
    return {
        "id": ch.id,
        "orgId": ch.org_id,
        "projectId": ch.project_id,
        "name": ch.name,
        "channelType": ch.channel_type,
        "webhookPreview": masked_url,
        "events": ch.events_json or [],
        "enabled": ch.enabled,
        "lastTriggeredAt": ch.last_triggered_at.isoformat() if ch.last_triggered_at else None,
        "lastError": ch.last_error,
        "createdAt": ch.created_at.isoformat() if ch.created_at else None,
    }


@router.get("/channels", response_model=list)
async def list_alert_channels(
    project_id: Optional[str] = None,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    org_id = user.org_id if user else None
    stmt = select(AlertChannel).order_by(AlertChannel.created_at.desc())
    if org_id:
        stmt = stmt.where((AlertChannel.org_id == org_id) | (AlertChannel.org_id.is_(None)))
    else:
        stmt = stmt.where(AlertChannel.org_id.is_(None))
    if project_id:
        stmt = stmt.where((AlertChannel.project_id == project_id) | (AlertChannel.project_id.is_(None)))

    rows = (await db.execute(stmt)).scalars().all()
    return [_serialize_channel(ch) for ch in rows]


@router.post("/channels", response_model=dict)
async def create_alert_channel(
    request: AlertChannelCreateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    if request.project_id:
        project = await db.get(Project, request.project_id)
        auth_service.enforce_project_access(project, user, require_write=True)

    try:
        clean_url = alert_service.validate_webhook_url(request.webhook_url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    ch = AlertChannel(
        id=str(uuid.uuid4()),
        org_id=user.org_id if user else None,
        project_id=request.project_id,
        name=request.name.strip(),
        channel_type=request.channel_type,
        encrypted_url=auth_service.encrypt_secret(clean_url),
        events_json=request.events or ["drift", "budget_cap", "retrain_failed"],
        enabled=request.enabled,
        created_at=utc_now(),
    )
    db.add(ch)
    await db.flush()
    return _serialize_channel(ch)


@router.post("/channels/{channel_id}/test", response_model=dict)
async def test_alert_channel(
    channel_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    ch = await db.get(AlertChannel, channel_id)
    if not ch:
        raise HTTPException(status_code=404, detail="Alert channel not found")
    if ch.org_id is not None and (user is None or user.org_id != ch.org_id):
        raise HTTPException(status_code=403, detail="Access denied to alert channel")

    res = await alert_service.send_channel_webhook(
        ch,
        event="test",
        title="AutoSage Test Alert",
        message=f"Webhook connectivity verified for channel '{ch.name}'.",
        project_id=ch.project_id,
        metadata={"channel_type": ch.channel_type, "channel_id": ch.id},
    )
    await db.flush()
    return res


@router.delete("/channels/{channel_id}", response_model=dict)
async def delete_alert_channel(
    channel_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    ch = await db.get(AlertChannel, channel_id)
    if not ch:
        raise HTTPException(status_code=404, detail="Alert channel not found")
    if ch.org_id is not None and (user is None or user.org_id != ch.org_id):
        raise HTTPException(status_code=403, detail="Access denied to alert channel")

    await db.delete(ch)
    await db.flush()
    return {"deleted": True, "id": channel_id}
