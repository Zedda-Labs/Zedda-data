"""
Lineage & SDK Pipeline Router
Provides ZenML-style full project DAG lineage and @pipeline/@step execution persistence.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import Project, PipelineRun, PipelineStepRun, User, generate_uuid, utc_now
from schemas import PipelineRunReportRequest, ProjectLineageResponse
from services import auth_service, lineage_service

router = APIRouter(tags=["Lineage & Pipelines"])


@router.get("/api/v1/projects/{project_id}/lineage", response_model=ProjectLineageResponse)
async def get_project_lineage(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return the validated artifact/execution DAG and timeline for a project."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)
    return await lineage_service.build_project_lineage(db, project_id)


@router.get("/api/v1/projects/{project_id}/pipelines")
async def list_project_pipelines(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """List persisted @pipeline runs and step executions for a project."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    runs = (
        await db.execute(
            select(PipelineRun)
            .where(PipelineRun.project_id == project_id)
            .order_by(PipelineRun.created_at.desc())
        )
    ).scalars().all()

    steps = (
        await db.execute(
            select(PipelineStepRun)
            .where(PipelineStepRun.project_id == project_id)
            .order_by(PipelineStepRun.execution_order.asc())
        )
    ).scalars().all()

    steps_by_run = {}
    for s in steps:
        steps_by_run.setdefault(s.pipeline_run_id, []).append(s)

    return [lineage_service.serialize_pipeline_run(r, steps_by_run.get(r.id, [])) for r in runs]


@router.post("/api/v1/sdk/pipelines")
async def record_sdk_pipeline(
    request: PipelineRunReportRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Persist an executed @pipeline DAG run and its @step executions from the Python SDK."""
    project = await db.get(Project, request.project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    now_ts = utc_now()
    pr_id = generate_uuid()
    pr = PipelineRun(
        id=pr_id,
        project_id=request.project_id,
        name=request.name,
        status=request.status,
        cache_enabled=request.cache_enabled,
        duration_ms=request.duration_ms,
        git_commit=request.git_commit,
        params_json=request.params,
        env_snapshot_json=request.env_snapshot,
        created_at=now_ts,
        completed_at=now_ts if request.status in ("completed", "failed") else None,
    )
    db.add(pr)
    await db.flush()

    created_steps = []
    # Map local temporary SDK step IDs -> persisted DB UUIDs so upstream links stay valid in DB
    local_to_db_id = {}
    ordered_steps = sorted(request.steps, key=lambda s: s.execution_order)
    for step_in in ordered_steps:
        db_step_id = generate_uuid()
        if step_in.id:
            local_to_db_id[step_in.id] = db_step_id
        resolved_upstream = [local_to_db_id.get(uid, uid) for uid in step_in.upstream_step_ids]
        sr = PipelineStepRun(
            id=db_step_id,
            pipeline_run_id=pr_id,
            project_id=request.project_id,
            step_name=step_in.step_name,
            execution_order=step_in.execution_order,
            status=step_in.status,
            cache_key=step_in.cache_key,
            cache_hit=step_in.cache_hit,
            duration_ms=step_in.duration_ms,
            inputs_json=step_in.inputs,
            outputs_json=step_in.outputs,
            upstream_step_ids_json=resolved_upstream,
            error_message=step_in.error_message,
            created_at=now_ts,
        )
        db.add(sr)
        created_steps.append(sr)

    await db.flush()
    return lineage_service.serialize_pipeline_run(pr, created_steps)
