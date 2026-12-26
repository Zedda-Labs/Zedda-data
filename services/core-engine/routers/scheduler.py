"""
AutoSage Core Engine — Recurring Scheduler Router (Task 3.4)
"""

import uuid
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import Dataset, Deployment, Project, ScheduledJob, User, utc_now
from schemas import ScheduledJobCreateRequest, ScheduledJobUpdateRequest
from services import auth_service, scheduler_service

router = APIRouter(prefix="/api/v1", tags=["Scheduler"])


def _serialize_job(job: ScheduledJob) -> dict:
    return {
        "id": job.id,
        "projectId": job.project_id,
        "deploymentId": job.deployment_id,
        "datasetId": job.dataset_id,
        "name": job.name,
        "jobType": job.job_type,
        "intervalMinutes": job.interval_minutes,
        "psiThreshold": job.psi_threshold,
        "autoRegisterStaging": bool(job.auto_register_staging),
        "enabled": bool(job.enabled),
        "lastRunAt": job.last_run_at.isoformat() if job.last_run_at else None,
        "nextRunAt": job.next_run_at.isoformat() if job.next_run_at else None,
        "lastStatus": job.last_status,
        "lastResult": job.last_result_json,
        "createdAt": job.created_at.isoformat() if job.created_at else None,
    }


@router.get("/projects/{project_id}/schedules", response_model=list)
async def list_schedules(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
    res = await db.execute(
        select(ScheduledJob).where(ScheduledJob.project_id == project_id).order_by(ScheduledJob.created_at.desc())
    )
    return [_serialize_job(j) for j in res.scalars().all()]


async def _validate_schedule_resources(
    db: AsyncSession,
    project_id: str,
    deployment_id: Optional[str],
    dataset_id: Optional[str],
) -> None:
    if deployment_id:
        dep = await db.get(Deployment, deployment_id)
        if not dep:
            raise HTTPException(status_code=404, detail="Scheduled deployment not found")
        if dep.project_id != project_id:
            raise HTTPException(
                status_code=403,
                detail="Access denied: deployment does not belong to the target project",
            )
    if dataset_id:
        ds = await db.get(Dataset, dataset_id)
        if not ds:
            raise HTTPException(status_code=404, detail="Scheduled dataset not found")
        if ds.project_id != project_id:
            raise HTTPException(
                status_code=403,
                detail="Access denied: dataset does not belong to the target project",
            )


@router.post("/projects/{project_id}/schedules", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_schedule(
    project_id: str,
    request: ScheduledJobCreateRequest,
    user: Optional[auth_service.AuthContext] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await _validate_schedule_resources(db, project_id, request.deployment_id, request.dataset_id)

    now_ts = utc_now()
    job = ScheduledJob(
        id=str(uuid.uuid4()),
        project_id=project_id,
        deployment_id=request.deployment_id,
        dataset_id=request.dataset_id,
        name=request.name.strip(),
        job_type=request.job_type,
        interval_minutes=request.interval_minutes,
        psi_threshold=request.psi_threshold,
        auto_register_staging=request.auto_register_staging,
        enabled=request.enabled,
        next_run_at=now_ts + timedelta(minutes=request.interval_minutes),
        created_at=now_ts,
    )
    db.add(job)
    await db.flush()
    return _serialize_job(job)


@router.patch("/schedules/{job_id}", response_model=dict)
async def update_schedule(
    job_id: str,
    request: ScheduledJobUpdateRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    job = await db.get(ScheduledJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scheduled job not found")
    project = await db.get(Project, job.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    if request.enabled is not None:
        job.enabled = request.enabled
    if request.interval_minutes is not None:
        job.interval_minutes = request.interval_minutes
    if request.psi_threshold is not None:
        job.psi_threshold = request.psi_threshold
    if request.auto_register_staging is not None:
        job.auto_register_staging = request.auto_register_staging
    await db.flush()
    return _serialize_job(job)


@router.delete("/schedules/{job_id}", response_model=dict)
async def delete_schedule(
    job_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    job = await db.get(ScheduledJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scheduled job not found")
    project = await db.get(Project, job.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await db.delete(job)
    await db.flush()
    return {"deleted": True, "id": job_id}


@router.post("/schedules/{job_id}/run-now", response_model=dict)
async def trigger_schedule_now(
    job_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Trigger a scheduled drift-check & auto-retrain evaluation immediately."""
    job = await db.get(ScheduledJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scheduled job not found")
    project = await db.get(Project, job.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)
    await db.commit()
    return await scheduler_service.run_scheduled_job_by_id(job_id)

