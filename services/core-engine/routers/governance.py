"""
AutoSage Core Engine — Governance & Model Registry Router
Handles model versioning, promotion gates (Draft -> Staging -> Production), rollback, and audit trails.
"""

import uuid
from typing import Dict, Any, Optional, List

from fastapi import APIRouter, HTTPException, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from config import settings
from database import get_db
from models.orm_models import (
    Project,
    TrainingRun,
    ModelArtifact,
    Deployment,
    PredictionFeedback,
    RegisteredModel,
    ModelVersion,
    GovernanceAuditLog,
    User,
    utc_now,
)
from schemas import (
    RegisterModelRequest,
    ApproveModelRequest,
    PromoteModelRequest,
)
from routers.inference import activate_deployment_for_artifact
from routers.projects import build_curl_example
from services import auth_service, governance_service

router = APIRouter(prefix="/api/v1", tags=["Governance & Registry"])


async def _get_feedback_summary_for_project(project_id: str, db: AsyncSession) -> Dict[str, Any]:
    dep_res = await db.execute(select(Deployment).where(Deployment.project_id == project_id))
    deps = dep_res.scalars().all()
    dep_ids = [d.id for d in deps]
    if not dep_ids:
        return {"totalFeedback": 0, "evaluatedCount": 0, "correctCount": 0, "accuracy": None, "byDeployment": {}}

    fb_res = await db.execute(
        select(PredictionFeedback).where(PredictionFeedback.deployment_id.in_(dep_ids))
    )
    items = fb_res.scalars().all()
    by_dep: Dict[str, Dict[str, Any]] = {}
    total_eval = 0
    total_corr = 0
    for item in items:
        bucket = by_dep.setdefault(item.deployment_id, {"total": 0, "evaluated": 0, "correct": 0, "accuracy": None})
        bucket["total"] += 1
        if item.is_correct is not None:
            bucket["evaluated"] += 1
            total_eval += 1
            if item.is_correct:
                bucket["correct"] += 1
                total_corr += 1
    for bucket in by_dep.values():
        if bucket["evaluated"] > 0:
            bucket["accuracy"] = round(bucket["correct"] / bucket["evaluated"], 4)

    return {
        "totalFeedback": len(items),
        "evaluatedCount": total_eval,
        "correctCount": total_corr,
        "accuracy": round(total_corr / total_eval, 4) if total_eval > 0 else None,
        "byDeployment": by_dep,
    }


async def _retire_deployment_if_any(deployment_id: Optional[str], db: AsyncSession, status: str = "retired"):
    if not deployment_id:
        return
    dep = await db.get(Deployment, deployment_id)
    if dep and dep.status == "active":
        dep.status = status


async def _demote_stage_occupants(
    rm: RegisteredModel,
    target_stage: str,
    exclude_version_id: str,
    actor: str,
    db: AsyncSession,
    new_stage: str = "archived",
):
    if target_stage not in ("staging", "production"):
        return
    res = await db.execute(
        select(ModelVersion)
        .where(ModelVersion.registered_model_id == rm.id)
        .where(ModelVersion.stage == target_stage)
        .where(ModelVersion.id != exclude_version_id)
    )
    for prev in res.scalars().all():
        prev_stage = prev.stage
        prev.stage = new_stage
        await _retire_deployment_if_any(prev.deployment_id, db, status="retired")
        governance_service.record_audit_log(
            db,
            rm.project_id,
            "model_version",
            prev.id,
            "archived",
            actor=actor,
            from_stage=prev_stage,
            to_stage=new_stage,
            details={"reason": f"Superseded by another version entering {target_stage}", "version": prev.version},
        )


def _sync_registered_model_stage_pointers(rm: RegisteredModel, versions: List[ModelVersion]):
    staging = next((v for v in sorted(versions, key=lambda x: x.version, reverse=True) if v.stage == "staging"), None)
    prod = next((v for v in sorted(versions, key=lambda x: x.version, reverse=True) if v.stage == "production"), None)
    rm.current_staging_version_id = staging.id if staging else None
    rm.current_production_version_id = prod.id if prod else None
    rm.updated_at = utc_now()


@router.get("/projects/{project_id}/registry", response_model=dict)
async def get_project_registry(
    project_id: str,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Return all registered models, versions, gate readiness checks, audit logs, and feedback stats."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=False)

    rm_res = await db.execute(
        select(RegisteredModel).where(RegisteredModel.project_id == project_id).order_by(RegisteredModel.updated_at.desc())
    )
    reg_models = rm_res.scalars().all()

    serialized_models = []
    gate_evaluations: Dict[str, Any] = {}
    for rm in reg_models:
        mv_res = await db.execute(
            select(ModelVersion).where(ModelVersion.registered_model_id == rm.id).order_by(ModelVersion.version.desc())
        )
        versions = mv_res.scalars().all()
        prod_version = next((v for v in versions if v.stage == "production"), None)
        for v in versions:
            gate_evaluations[v.id] = governance_service.evaluate_promotion_gates(v, prod_version)
        serialized_models.append(governance_service.serialize_registered_model(rm, versions))

    audit_res = await db.execute(
        select(GovernanceAuditLog)
        .where(GovernanceAuditLog.project_id == project_id)
        .order_by(GovernanceAuditLog.created_at.desc())
        .limit(200)
    )
    audit_logs = [governance_service.serialize_audit_log(a) for a in audit_res.scalars().all()]
    feedback_summary = await _get_feedback_summary_for_project(project_id, db)

    return {
        "registeredModels": serialized_models,
        "gateEvaluations": gate_evaluations,
        "auditLogs": audit_logs,
        "feedbackSummary": feedback_summary,
    }


@router.post("/projects/{project_id}/registry/register", response_model=dict)
async def register_model_version(
    project_id: str,
    request: RegisterModelRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Register a trained model artifact into the project's Model Registry (Draft or Staging)."""
    project = await db.get(Project, project_id)
    auth_service.enforce_project_access(project, user, require_write=True)

    artifact = await db.get(ModelArtifact, request.model_artifact_id)
    if not artifact:
        raise HTTPException(status_code=404, detail="Model artifact not found")
    run = await db.get(TrainingRun, artifact.training_run_id)
    if not run or run.project_id != project_id:
        raise HTTPException(status_code=404, detail="Model artifact does not belong to this project")

    target_name = (request.registered_model_name or "").strip() or f"{project.name} - {artifact.algorithm}"
    rm_res = await db.execute(
        select(RegisteredModel)
        .where(RegisteredModel.project_id == project_id)
        .where(RegisteredModel.name == target_name)
    )
    rm = rm_res.scalar_one_or_none()
    if not rm:
        model_type = (
            "vision_cnn" if artifact.problem_type == "vision"
            else "tabular_dl" if artifact.framework in ("pytorch", "torchvision")
            else "tabular_ml"
        )
        rm = RegisteredModel(
            id=str(uuid.uuid4()),
            project_id=project_id,
            name=target_name,
            description=request.description,
            model_type=model_type,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        db.add(rm)
        await db.flush()

    max_v_res = await db.execute(
        select(func.max(ModelVersion.version)).where(ModelVersion.registered_model_id == rm.id)
    )
    next_version = int(max_v_res.scalar() or 0) + 1

    version_id = str(uuid.uuid4())
    actor = auth_service.resolve_actor_identity(user)
    card = governance_service.build_model_card(artifact, run, target_name)
    mv = ModelVersion(
        id=version_id,
        registered_model_id=rm.id,
        project_id=project_id,
        training_run_id=run.id,
        model_artifact_id=artifact.id,
        version=next_version,
        stage=request.initial_stage,
        algorithm=artifact.algorithm,
        framework=artifact.framework or "sklearn",
        metrics_json=artifact.metrics_json or {},
        params_json={"testSize": run.test_size, "cvFolds": run.cv_folds, "targetColumn": run.target_column},
        model_card_json=card,
        is_approved=False,
        registered_by=actor,
        promoted_by=actor if request.initial_stage == "staging" else None,
        promoted_at=utc_now() if request.initial_stage == "staging" else None,
        notes=request.notes,
        created_at=utc_now(),
    )
    db.add(mv)
    await db.flush()

    deployment_payload = None
    if request.initial_stage == "staging" and artifact.storage_key:
        await _demote_stage_occupants(rm, "staging", mv.id, actor, db)
        dep = await activate_deployment_for_artifact(
            project=project,
            artifact=artifact,
            db=db,
            stage="staging",
            model_version_id=mv.id,
        )
        mv.deployment_id = dep.id
        deployment_payload = {
            "id": dep.id,
            "version": dep.version,
            "stage": dep.stage,
            "api_key": dep.api_key,
            "endpoint_path": dep.endpoint_path,
            "curl_example": build_curl_example(dep.endpoint_path, dep.api_key, dep.feature_columns),
        }

    all_versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.registered_model_id == rm.id))
    ).scalars().all()
    _sync_registered_model_stage_pointers(rm, all_versions)

    governance_service.record_audit_log(
        db,
        project_id,
        "model_version",
        mv.id,
        "registered",
        actor=actor,
        from_stage=None,
        to_stage=request.initial_stage,
        details={
            "registeredModelName": rm.name,
            "version": mv.version,
            "algorithm": mv.algorithm,
            "primaryScore": card.get("primaryScore"),
        },
    )
    await db.flush()

    return {
        "registeredModel": governance_service.serialize_registered_model(rm, all_versions),
        "version": governance_service.serialize_version(mv),
        "deployment": deployment_payload,
    }


@router.post("/registry/versions/{version_id}/approve", response_model=dict)
async def approve_model_version(
    version_id: str,
    request: ApproveModelRequest,
    user: Optional[auth_service.AuthContext] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """Record reviewer sign-off (or rejection) required for Production promotion (RBAC: admin/data_scientist)."""
    mv = await db.get(ModelVersion, version_id)
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found")
    project = await db.get(Project, mv.project_id)
    auth_service.enforce_project_access(
        project, user, require_write=True, allowed_roles=auth_service.ADMIN_OR_DS_ROLES
    )

    actor = auth_service.resolve_actor_identity(user)
    override_used = False
    override_reason = (request.reason or request.notes or "").strip()

    if settings.is_production and request.approved:
        self_registered = bool(
            mv.registered_by
            and (
                mv.registered_by == actor
                or (user is not None and mv.registered_by in {user.id, user.email})
            )
        )
        if self_registered:
            if not (user is not None and user.role == "admin" and request.override and override_reason):
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "Separation of duties: registrant cannot approve their own model version in production "
                        "without an explicit authorized admin override and audit reason"
                    ),
                )
            override_used = True

    mv.is_approved = bool(request.approved)
    mv.approved_by = actor if request.approved else None
    mv.approved_at = utc_now() if request.approved else None
    if request.notes:
        mv.notes = request.notes

    governance_service.record_audit_log(
        db,
        mv.project_id,
        "model_version",
        mv.id,
        "approved" if request.approved else "rejected",
        actor=actor,
        from_stage=mv.stage,
        to_stage=mv.stage,
        details={
            "version": mv.version,
            "notes": request.notes,
            "selfApprovalOverride": override_used,
            "overrideReason": override_reason if override_used else None,
        },
    )
    await db.flush()
    return {"version": governance_service.serialize_version(mv)}


@router.post("/registry/versions/{version_id}/promote", response_model=dict)
async def promote_model_version(
    version_id: str,
    request: PromoteModelRequest,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Promote or transition a ModelVersion to Draft, Staging, Production, or Archived.
    Enforces Governance Gates and RBAC (admin/data_scientist only for Production).
    """
    mv = await db.get(ModelVersion, version_id)
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found")
    rm = await db.get(RegisteredModel, mv.registered_model_id)
    project = await db.get(Project, mv.project_id)
    if not rm or not project:
        raise HTTPException(status_code=404, detail="Parent registered model or project not found")
    allowed = auth_service.ADMIN_OR_DS_ROLES if request.target_stage == "production" else auth_service.WRITE_ROLES
    auth_service.enforce_project_access(project, user, require_write=True, allowed_roles=allowed)

    target_stage = request.target_stage
    from_stage = mv.stage

    prod_res = await db.execute(
        select(ModelVersion)
        .where(ModelVersion.registered_model_id == rm.id)
        .where(ModelVersion.stage == "production")
    )
    current_prod = prod_res.scalars().first()

    gate_eval = governance_service.evaluate_promotion_gates(mv, current_prod)
    if target_stage == "production" and not gate_eval["passed"]:
        if not request.force:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Production promotion blocked by governance gates",
                    "failed_gates": gate_eval["failed_gates"],
                    "checks": gate_eval["checks"],
                },
            )
        if not (request.reason or "").strip():
            raise HTTPException(
                status_code=422,
                detail="An explicit audit reason is required when using force=True to override promotion gates",
            )

    actor = auth_service.resolve_actor_identity(user)

    if target_stage in ("staging", "production"):
        await _demote_stage_occupants(rm, target_stage, mv.id, actor, db)

    mv.stage = target_stage
    mv.promoted_by = actor
    mv.promoted_at = utc_now()
    if request.reason:
        mv.notes = request.reason

    deployment_payload = None
    if target_stage in ("staging", "production") and mv.model_artifact_id:
        artifact = await db.get(ModelArtifact, mv.model_artifact_id)
        if artifact and artifact.storage_key:
            dep = await activate_deployment_for_artifact(
                project=project,
                artifact=artifact,
                db=db,
                stage=target_stage,
                model_version_id=mv.id,
            )
            mv.deployment_id = dep.id
            deployment_payload = {
                "id": dep.id,
                "version": dep.version,
                "stage": dep.stage,
                "status": dep.status,
                "api_key": dep.api_key,
                "endpoint_path": dep.endpoint_path,
                "curl_example": build_curl_example(dep.endpoint_path, dep.api_key, dep.feature_columns),
            }
    elif target_stage in ("draft", "archived"):
        await _retire_deployment_if_any(mv.deployment_id, db, status="retired")

    all_versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.registered_model_id == rm.id))
    ).scalars().all()
    _sync_registered_model_stage_pointers(rm, all_versions)

    action_name = (
        "promoted_production" if target_stage == "production"
        else "promoted_staging" if target_stage == "staging"
        else "archived" if target_stage == "archived"
        else "demoted_draft"
    )
    governance_service.record_audit_log(
        db,
        mv.project_id,
        "model_version",
        mv.id,
        action_name,
        actor=actor,
        from_stage=from_stage,
        to_stage=target_stage,
        details={
            "version": mv.version,
            "forcedOverride": bool(request.force and not gate_eval["passed"]),
            "reason": request.reason,
            "gateChecks": gate_eval["checks"],
        },
    )
    await db.flush()

    return {
        "version": governance_service.serialize_version(mv),
        "registeredModel": governance_service.serialize_registered_model(rm, all_versions),
        "deployment": deployment_payload,
        "gateEvaluation": gate_eval,
    }


@router.post("/registry/versions/{version_id}/rollback", response_model=dict)
async def rollback_to_version(
    version_id: str,
    request: Optional[PromoteModelRequest] = None,
    user: Optional[User] = Depends(auth_service.get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Roll back Production to a previously registered ModelVersion, archiving the current Production version
    and atomically restoring an active Production deployment (RBAC: admin/data_scientist).
    """
    mv = await db.get(ModelVersion, version_id)
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found")
    rm = await db.get(RegisteredModel, mv.registered_model_id)
    project = await db.get(Project, mv.project_id)
    if not rm or not project:
        raise HTTPException(status_code=404, detail="Parent registered model or project not found")
    auth_service.enforce_project_access(
        project, user, require_write=True, allowed_roles=auth_service.ADMIN_OR_DS_ROLES
    )

    if mv.stage == "production":
        raise HTTPException(status_code=400, detail="Target version is already active in Production")

    actor = auth_service.resolve_actor_identity(user)
    reason = (request.reason if request else None) or "Manual rollback to verified prior version"
    from_stage = mv.stage

    await _demote_stage_occupants(rm, "production", mv.id, actor, db, new_stage="archived")

    mv.stage = "production"
    mv.promoted_by = actor
    mv.promoted_at = utc_now()
    mv.notes = reason

    deployment_payload = None
    if mv.model_artifact_id:
        artifact = await db.get(ModelArtifact, mv.model_artifact_id)
        if artifact and artifact.storage_key:
            dep = await activate_deployment_for_artifact(
                project=project,
                artifact=artifact,
                db=db,
                stage="production",
                model_version_id=mv.id,
            )
            mv.deployment_id = dep.id
            deployment_payload = {
                "id": dep.id,
                "version": dep.version,
                "stage": dep.stage,
                "status": dep.status,
                "api_key": dep.api_key,
                "endpoint_path": dep.endpoint_path,
                "curl_example": build_curl_example(dep.endpoint_path, dep.api_key, dep.feature_columns),
            }

    all_versions = (
        await db.execute(select(ModelVersion).where(ModelVersion.registered_model_id == rm.id))
    ).scalars().all()
    _sync_registered_model_stage_pointers(rm, all_versions)

    governance_service.record_audit_log(
        db,
        mv.project_id,
        "model_version",
        mv.id,
        "rollback",
        actor=actor,
        from_stage=from_stage,
        to_stage="production",
        details={"version": mv.version, "reason": reason},
    )
    await db.flush()

    return {
        "version": governance_service.serialize_version(mv),
        "registeredModel": governance_service.serialize_registered_model(rm, all_versions),
        "deployment": deployment_payload,
    }


@router.get("/registry/resolve", response_model=dict)
async def resolve_registered_model(
    request: Request,
    model: str = Query(..., min_length=1),
    stage: str = Query(default="production", pattern="^(draft|staging|production|archived)$"),
    project_id: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Resolve a registered model name + stage into artifact metadata, ONNX download path, and deployment ID."""
    user, token_dep = await auth_service.resolve_deployment_or_user(request, db)
    effective_pid = project_id or (token_dep.project_id if token_dep is not None else None)
    if token_dep is not None and effective_pid != token_dep.project_id:
        raise HTTPException(status_code=403, detail="Deployment key does not belong to requested project_id")

    stmt = select(RegisteredModel).where(RegisteredModel.name == model)
    if effective_pid:
        stmt = stmt.where(RegisteredModel.project_id == effective_pid)
    rms = (await db.execute(stmt.order_by(RegisteredModel.updated_at.desc()))).scalars().all()
    if not rms:
        raise HTTPException(status_code=404, detail=f"Registered model '{model}' not found")

    rm: Optional[RegisteredModel] = None
    last_auth_exc: Optional[HTTPException] = None
    for candidate in rms:
        proj = await db.get(Project, candidate.project_id)
        if token_dep is not None:
            if candidate.project_id == token_dep.project_id:
                rm = candidate
                break
        else:
            try:
                auth_service.enforce_project_access(proj, user, require_write=False)
                rm = candidate
                break
            except HTTPException as exc:
                last_auth_exc = exc
                continue
    if rm is None:
        if last_auth_exc is not None:
            raise last_auth_exc
        raise HTTPException(status_code=403, detail="Access denied to registered model")

    mv_res = await db.execute(
        select(ModelVersion)
        .where(ModelVersion.registered_model_id == rm.id)
        .where(ModelVersion.stage == stage)
        .order_by(ModelVersion.version.desc())
    )
    mv = mv_res.scalars().first()
    if not mv:
        raise HTTPException(status_code=404, detail=f"No '{stage}' version found for '{model}'")

    artifact = await db.get(ModelArtifact, mv.model_artifact_id) if mv.model_artifact_id else None
    run = await db.get(TrainingRun, artifact.training_run_id) if artifact else None
    dep = await db.get(Deployment, mv.deployment_id) if mv.deployment_id else None
    if dep is None and artifact is not None:
        dep = (
            await db.execute(
                select(Deployment)
                .where(Deployment.project_id == rm.project_id)
                .where(Deployment.model_artifact_id == artifact.id)
                .where(Deployment.status == "active")
                .order_by(Deployment.created_at.desc())
            )
        ).scalars().first()

    return {
        "project_id": rm.project_id,
        "registered_model_id": rm.id,
        "registered_model_name": rm.name,
        "version_id": mv.id,
        "version": mv.version,
        "stage": mv.stage,
        "artifact_id": artifact.id if artifact else None,
        "algorithm": artifact.algorithm if artifact else mv.algorithm,
        "framework": artifact.framework if artifact else mv.framework,
        "problem_type": artifact.problem_type if artifact else "classification",
        "target_column": run.target_column if run else None,
        "feature_columns": (run.feature_columns if run else None) or (dep.feature_columns if dep else []),
        "target_classes": artifact.target_classes_json if artifact else None,
        "decision_threshold": artifact.decision_threshold if artifact else None,
        "label_map": artifact.label_map_json if artifact else None,
        "deployment_id": dep.id if dep else None,
        "endpoint_path": dep.endpoint_path if dep else None,
        "onnx_download_url": f"/api/v1/export/models/{artifact.id}/onnx" if artifact else None,
        "onnx_cached": bool(artifact and artifact.onnx_storage_key),
    }
