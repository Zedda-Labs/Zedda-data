"""
AutoSage Core Engine — Recurring Scheduler & Drift-Triggered Auto-Retrain Engine (Task 3.4)
"""

import asyncio
import logging
import uuid
from datetime import timedelta
from typing import Any, Dict, Optional

from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

import database
from models.orm_models import (
    Dataset,
    Deployment,
    DriftReport,
    ModelArtifact,
    ModelVersion,
    PredictionLog,
    Project,
    RegisteredModel,
    ScheduledJob,
    TrainingRun,
    utc_now,
)
from services import alert_service, drift_service, governance_service, quota_service
from services.async_utils import run_cpu_bound

logger = logging.getLogger("autosage.scheduler")
_JOB_LEASE_SECONDS = 600


async def _try_claim_job(
    db: AsyncSession,
    job_id: str,
    worker_token: str,
    *,
    lease_seconds: int = _JOB_LEASE_SECONDS,
) -> bool:
    """Atomically claim a job lease if unowned or expired without holding row locks during ML work."""
    now_ts = utc_now()
    lease_until = now_ts + timedelta(seconds=max(30, lease_seconds))
    res = await db.execute(
        update(ScheduledJob)
        .where(ScheduledJob.id == job_id)
        .where(ScheduledJob.enabled.is_(True))
        .where((ScheduledJob.locked_until.is_(None)) | (ScheduledJob.locked_until < now_ts))
        .values(locked_by=worker_token, locked_until=lease_until)
    )
    return int(res.rowcount or 0) == 1


async def _release_job_lease(
    job_id: str,
    worker_token: str,
    *,
    advance_schedule: bool = True,
    status: Optional[str] = None,
    result_payload: Optional[Dict[str, Any]] = None,
) -> None:
    """Release a claimed lease (only if still owned by worker_token) and advance next_run_at cleanly."""
    async with database.AsyncSessionLocal() as db:
        job = await db.get(ScheduledJob, job_id)
        if not job:
            return
        if job.locked_by and job.locked_by != worker_token:
            return
        now_ts = utc_now()
        job.locked_by = None
        job.locked_until = None
        if advance_schedule:
            job.last_run_at = now_ts
            job.next_run_at = now_ts + timedelta(minutes=max(1, int(job.interval_minutes or 60)))
        if status is not None:
            job.last_status = status
        if result_payload is not None:
            job.last_result_json = result_payload
        await db.commit()


async def run_scheduled_job_by_id(
    job_id: str,
    *,
    _claim_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a ScheduledJob atomically: compute live drift and trigger quota-checked auto-retrain."""
    worker_token = _claim_token or str(uuid.uuid4())
    run_id: Optional[str] = None
    drift_rep_id: Optional[str] = None
    psi_score: float = 0.0

    try:
        async with database.AsyncSessionLocal() as db:
            job = await db.get(ScheduledJob, job_id)
            if not job:
                return {"status": "not_found", "job_id": job_id}

            if _claim_token is None:
                # Manual / direct trigger must also claim atomically (even if enabled=False via explicit force? Wait: run-now only when not locked!)
                now_ts = utc_now()
                lease_until = now_ts + timedelta(seconds=_JOB_LEASE_SECONDS)
                claim_res = await db.execute(
                    update(ScheduledJob)
                    .where(ScheduledJob.id == job_id)
                    .where((ScheduledJob.locked_until.is_(None)) | (ScheduledJob.locked_until < now_ts))
                    .values(locked_by=worker_token, locked_until=lease_until)
                )
                await db.commit()
                if int(claim_res.rowcount or 0) != 1:
                    return {"status": "locked_skip", "reason": "Job is currently being executed by another worker"}
                await db.refresh(job)
            elif job.locked_by != worker_token:
                return {"status": "locked_skip", "reason": "Job claim lost to another worker"}

            project = await db.get(Project, job.project_id)
            if not project:
                await _release_job_lease(
                    job_id, worker_token, status="failed", result_payload={"error": "Project not found"}
                )
                return {"status": "failed", "error": "Project not found"}

            # Relational ownership validation (AUTH-06)
            deployment: Optional[Deployment] = None
            if job.deployment_id:
                deployment = await db.get(Deployment, job.deployment_id)
                if not deployment or deployment.project_id != project.id:
                    await _release_job_lease(
                        job_id,
                        worker_token,
                        status="failed",
                        result_payload={"error": "Deployment missing or does not belong to job project"},
                    )
                    return {"status": "failed", "error": "Deployment does not belong to job project"}
            else:
                deployment = (
                    await db.execute(
                        select(Deployment)
                        .where(Deployment.project_id == project.id)
                        .where(Deployment.status == "active")
                        .order_by(Deployment.created_at.desc())
                    )
                ).scalars().first()

            if deployment is None:
                await _release_job_lease(
                    job_id,
                    worker_token,
                    status="skipped",
                    result_payload={"reason": "No active deployment found to monitor"},
                )
                return {"status": "skipped", "reason": "No active deployment found"}

            # Compute live PSI drift report
            logs = (
                await db.execute(
                    select(PredictionLog)
                    .where(PredictionLog.deployment_id == deployment.id)
                    .order_by(PredictionLog.created_at.desc())
                    .limit(1000)
                )
            ).scalars().all()
            logs_data = [{"input_json": l.input_json, "output_json": l.output_json} for l in logs]
            drift_result = await run_cpu_bound(
                drift_service.compute_full_drift_report,
                deployment.baseline_distributions_json or {},
                logs_data,
                deployment.feature_columns or [],
            )

            drift_rep = DriftReport(
                id=str(uuid.uuid4()),
                deployment_id=deployment.id,
                overall_drift_score=drift_result["overallDriftScore"],
                drift_level=drift_result["driftLevel"],
                feature_psi_json={
                    "scores": drift_result["featurePsi"],
                    "details": drift_result["featureDetails"],
                    "predictionDrift": drift_result["predictionDrift"],
                    "baselineRowCount": drift_result["baselineRowCount"],
                    "currentRowCount": len(logs),
                },
                recommendation=drift_result["recommendation"],
            )
            db.add(drift_rep)
            await db.flush()
            drift_rep_id = drift_rep.id

            psi_score = float(drift_result["overallDriftScore"])
            threshold_val = float(job.psi_threshold if job.psi_threshold is not None else 0.2)
            exceeded = psi_score >= threshold_val

            if not exceeded:
                result_payload = {
                    "driftReportId": drift_rep.id,
                    "overallDriftScore": psi_score,
                    "threshold": job.psi_threshold,
                    "retrainTriggered": False,
                }
                await db.commit()
                await _release_job_lease(job_id, worker_token, status="healthy", result_payload=result_payload)
                return {"status": "healthy", **result_payload}

            # Dispatch outbound drift alert webhook cleanly
            await alert_service.dispatch_alerts(
                db,
                event="drift",
                title=f"Drift Alert: {project.name}",
                message=f"Production PSI {psi_score:.4f} exceeded threshold {threshold_val:.4f}; auto-retrain initiated.",
                org_id=project.org_id,
                project_id=project.id,
                metadata={"deployment_id": deployment.id, "psi_score": psi_score, "drift_level": drift_result["driftLevel"]},
            )

            # Enforce monthly training_runs quota on scheduled auto-retraining (INFRA-03)
            if project.org_id:
                try:
                    await quota_service.enforce_quota(db, project.org_id, "training_runs", increment=1.0)
                except HTTPException as q_exc:
                    await db.commit()
                    quota_payload = {
                        "driftReportId": drift_rep.id,
                        "overallDriftScore": psi_score,
                        "threshold": job.psi_threshold,
                        "retrainTriggered": False,
                        "error": q_exc.detail,
                    }
                    await _release_job_lease(job_id, worker_token, status="quota_exceeded", result_payload=quota_payload)
                    return {"status": "quota_exceeded", **quota_payload}

            # Resolve & validate dataset ownership (AUTH-06)
            dataset: Optional[Dataset] = None
            if job.dataset_id:
                dataset = await db.get(Dataset, job.dataset_id)
                if not dataset or dataset.project_id != project.id:
                    await db.commit()
                    await _release_job_lease(
                        job_id,
                        worker_token,
                        status="failed",
                        result_payload={"error": "Dataset missing or does not belong to job project", "overallDriftScore": psi_score},
                    )
                    return {"status": "failed", "error": "Dataset does not belong to job project"}
            else:
                dataset = (
                    await db.execute(
                        select(Dataset)
                        .where(Dataset.project_id == project.id)
                        .where(Dataset.modality == "tabular")
                        .order_by(Dataset.created_at.desc())
                    )
                ).scalars().first()

            if dataset is None:
                await db.commit()
                await _release_job_lease(
                    job_id,
                    worker_token,
                    status="failed",
                    result_payload={"error": "No tabular dataset available for auto-retrain", "overallDriftScore": psi_score},
                )
                return {"status": "failed", "error": "No tabular dataset available"}

            target_col = deployment.target_column
            problem_type = deployment.problem_type or "classification"
            if problem_type == "vision":
                await db.commit()
                await _release_job_lease(
                    job_id,
                    worker_token,
                    status="skipped",
                    result_payload={"reason": "Vision auto-retrain skipped", "overallDriftScore": psi_score},
                )
                return {"status": "skipped", "reason": "Vision auto-retrain not applicable"}

            run_id = str(uuid.uuid4())
            run = TrainingRun(
                id=run_id,
                project_id=project.id,
                dataset_id=dataset.id,
                problem_type=problem_type,
                target_column=target_col,
                feature_columns=deployment.feature_columns,
                test_size=0.2,
                cv_folds=3,
                status="queued",
                started_at=utc_now(),
            )
            db.add(run)
            await quota_service.record_usage(db, project.org_id, "training_runs", 1.0, project_id=project.id)
            dataset_id = dataset.id
            project_id_val = project.id
            feat_cols = deployment.feature_columns
            await db.commit()

        # Execute heavy training OUTSIDE any held DB lock or transaction!
        from routers.training import _execute_training_job

        await _execute_training_job(
            run_id=run_id,
            dataset_id=dataset_id,
            project_id=project_id_val,
            target_column=target_col,
            problem_type=problem_type,
            test_size=0.2,
            cv_folds=3,
            feature_columns=feat_cols,
            include_neural_network=False,
            dl_epochs=10,
        )

        registered_info = None
        async with database.AsyncSessionLocal() as db:
            job = await db.get(ScheduledJob, job_id)
            project = await db.get(Project, project_id_val)
            run = await db.get(TrainingRun, run_id)
            if run and run.status == "completed" and run.best_model_id and job and project and job.auto_register_staging:
                artifact = await db.get(ModelArtifact, run.best_model_id)
                if artifact:
                    reg_name = f"{project.name} - AutoRetrain"
                    rm = (
                        await db.execute(
                            select(RegisteredModel)
                            .where(RegisteredModel.project_id == project.id)
                            .where(RegisteredModel.name == reg_name)
                        )
                    ).scalar_one_or_none()
                    if not rm:
                        rm = RegisteredModel(
                            id=str(uuid.uuid4()),
                            project_id=project.id,
                            name=reg_name,
                            model_type="tabular_ml",
                            created_at=utc_now(),
                            updated_at=utc_now(),
                        )
                        db.add(rm)
                        await db.flush()

                    max_v = (
                        await db.execute(select(func.max(ModelVersion.version)).where(ModelVersion.registered_model_id == rm.id))
                    ).scalar() or 0
                    mv = ModelVersion(
                        id=str(uuid.uuid4()),
                        registered_model_id=rm.id,
                        project_id=project.id,
                        training_run_id=run.id,
                        model_artifact_id=artifact.id,
                        version=int(max_v) + 1,
                        stage="staging",
                        algorithm=artifact.algorithm,
                        framework=artifact.framework or "sklearn",
                        metrics_json=artifact.metrics_json or {},
                        params_json={"autoRetrain": True, "psiScore": psi_score},
                        model_card_json=governance_service.build_model_card(artifact, run, reg_name),
                        is_approved=False,
                        registered_by="scheduler",
                        promoted_by="scheduler",
                        promoted_at=utc_now(),
                        notes=f"Auto-registered challenger after PSI={psi_score:.4f} exceeded threshold={job.psi_threshold}",
                        created_at=utc_now(),
                    )
                    db.add(mv)
                    rm.current_staging_version_id = mv.id
                    rm.updated_at = utc_now()
                    governance_service.record_audit_log(
                        db,
                        project.id,
                        "scheduler",
                        mv.id,
                        "auto_retrain_triggered",
                        actor="scheduler",
                        to_stage="staging",
                        details={"jobId": job.id, "psiScore": psi_score, "runId": run.id, "version": mv.version},
                    )
                    registered_info = {"registeredModelId": rm.id, "versionId": mv.id, "version": mv.version, "stage": "staging"}

            final_status = "retrained" if (run and run.status == "completed") else "failed"
            if final_status == "failed" and project:
                await alert_service.dispatch_alerts(
                    db,
                    event="retrain_failed",
                    title=f"Auto-Retrain Failed: {project.name}",
                    message=f"Scheduled retrain run {run_id} ended with status '{run.status if run else 'unknown'}'.",
                    org_id=project.org_id,
                    project_id=project.id,
                    metadata={"run_id": run_id, "psi_score": psi_score},
                )
            result_payload = {
                "driftReportId": drift_rep_id,
                "overallDriftScore": psi_score,
                "threshold": job.psi_threshold if job else None,
                "retrainTriggered": True,
                "trainingRunId": run_id,
                "trainingStatus": run.status if run else "unknown",
                "registeredStaging": registered_info,
            }
            await db.commit()

        await _release_job_lease(job_id, worker_token, status=final_status, result_payload=result_payload)
        return {"status": final_status, **result_payload}
    except Exception as exc:
        logger.exception("Scheduled job %s failed unexpectedly: %s", job_id, exc)
        try:
            await _release_job_lease(
                job_id,
                worker_token,
                advance_schedule=False,
                status="failed",
                result_payload={"error": str(exc)},
            )
        except Exception:
            pass
        raise


async def run_due_jobs_tick() -> int:
    """Atomically claim due enabled ScheduledJobs using DB locks/leases and execute each once."""
    now_ts = utc_now()
    worker_token = f"sched-{uuid.uuid4().hex[:12]}"
    claimed_ids: list[str] = []

    async with database.AsyncSessionLocal() as db:
        stmt = (
            select(ScheduledJob.id)
            .where(ScheduledJob.enabled.is_(True))
            .where((ScheduledJob.next_run_at.is_(None)) | (ScheduledJob.next_run_at <= now_ts))
            .where((ScheduledJob.locked_until.is_(None)) | (ScheduledJob.locked_until < now_ts))
        )
        dialect_name = getattr(getattr(db.bind, "dialect", None), "name", "")
        if dialect_name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)

        due_ids = [r[0] for r in (await db.execute(stmt)).all()]
        for jid in due_ids:
            if await _try_claim_job(db, jid, worker_token):
                claimed_ids.append(jid)
        await db.commit()

    executed = 0
    for jid in claimed_ids:
        try:
            res = await run_scheduled_job_by_id(jid, _claim_token=worker_token)
            if res.get("status") != "locked_skip":
                executed += 1
        except Exception as e:
            logger.exception(f"Scheduled job {jid} failed: {e}")
    return executed


async def scheduler_background_loop(stop_event: asyncio.Event, interval_seconds: int = 60):
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            break
        except asyncio.TimeoutError:
            try:
                await run_due_jobs_tick()
            except Exception as e:
                logger.warning(f"Scheduler tick warning: {e}")

