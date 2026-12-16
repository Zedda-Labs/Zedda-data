"""
AutoSage Core Engine — Recurring Scheduler & Drift-Triggered Auto-Retrain Engine (Task 3.4)
"""

import asyncio
import logging
import uuid
from datetime import timedelta
from typing import Any, Dict, Optional

from sqlalchemy import func, select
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
from services import alert_service, drift_service, governance_service

logger = logging.getLogger("autosage.scheduler")


async def run_scheduled_job_by_id(job_id: str) -> Dict[str, Any]:
    """Execute a ScheduledJob: compute live drift and trigger auto-retrain + Staging registration if PSI exceeds threshold."""
    async with database.AsyncSessionLocal() as db:
        job = await db.get(ScheduledJob, job_id)
        if not job:
            return {"status": "not_found", "job_id": job_id}

        project = await db.get(Project, job.project_id)
        if not project:
            job.last_status = "failed"
            job.last_result_json = {"error": "Project not found"}
            await db.commit()
            return {"status": "failed", "error": "Project not found"}

        now_ts = utc_now()
        job.last_run_at = now_ts
        job.next_run_at = now_ts + timedelta(minutes=max(1, int(job.interval_minutes or 60)))

        # Resolve target deployment
        deployment: Optional[Deployment] = None
        if job.deployment_id:
            deployment = await db.get(Deployment, job.deployment_id)
        if deployment is None:
            deployment = (
                await db.execute(
                    select(Deployment)
                    .where(Deployment.project_id == project.id)
                    .where(Deployment.status == "active")
                    .order_by(Deployment.created_at.desc())
                )
            ).scalars().first()

        if deployment is None:
            job.last_status = "skipped"
            job.last_result_json = {"reason": "No active deployment found to monitor"}
            await db.commit()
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
        drift_result = drift_service.compute_full_drift_report(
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

        psi_score = float(drift_result["overallDriftScore"])
        exceeded = psi_score >= float(job.psi_threshold or 0.2)

        if not exceeded:
            job.last_status = "healthy"
            result_payload = {
                "driftReportId": drift_rep.id,
                "overallDriftScore": psi_score,
                "threshold": job.psi_threshold,
                "retrainTriggered": False,
            }
            job.last_result_json = result_payload
            await db.commit()
            return {"status": "healthy", **result_payload}

        # Dispatch outbound drift alert webhook cleanly
        await alert_service.dispatch_alerts(
            db,
            event="drift",
            title=f"Drift Alert: {project.name}",
            message=f"Production PSI {psi_score:.4f} exceeded threshold {float(job.psi_threshold or 0.2):.4f}; auto-retrain initiated.",
            org_id=project.org_id,
            project_id=project.id,
            metadata={"deployment_id": deployment.id, "psi_score": psi_score, "drift_level": drift_result["driftLevel"]},
        )

        # Drift exceeded -> resolve dataset & retrain
        dataset: Optional[Dataset] = await db.get(Dataset, job.dataset_id) if job.dataset_id else None
        if dataset is None:
            dataset = (
                await db.execute(
                    select(Dataset)
                    .where(Dataset.project_id == project.id)
                    .where(Dataset.modality == "tabular")
                    .order_by(Dataset.created_at.desc())
                )
            ).scalars().first()

        if dataset is None:
            job.last_status = "failed"
            job.last_result_json = {"error": "No tabular dataset available for auto-retrain", "overallDriftScore": psi_score}
            await db.commit()
            return {"status": "failed", "error": "No tabular dataset available"}

        target_col = deployment.target_column
        problem_type = deployment.problem_type or "classification"
        if problem_type == "vision":
            job.last_status = "skipped"
            job.last_result_json = {"reason": "Vision auto-retrain skipped", "overallDriftScore": psi_score}
            await db.commit()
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
        await db.commit()

    # Execute training synchronously in this worker/scheduler task
    from routers.training import _execute_training_job

    await _execute_training_job(
        run_id=run_id,
        dataset_id=dataset.id,
        project_id=project.id,
        target_column=target_col,
        problem_type=problem_type,
        test_size=0.2,
        cv_folds=3,
        feature_columns=deployment.feature_columns,
        include_neural_network=False,
        dl_epochs=10,
    )

    registered_info = None
    async with database.AsyncSessionLocal() as db:
        job = await db.get(ScheduledJob, job_id)
        run = await db.get(TrainingRun, run_id)
        if run and run.status == "completed" and run.best_model_id and job and job.auto_register_staging:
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

        if job:
            job.last_status = "retrained" if (run and run.status == "completed") else "failed"
            if job.last_status == "failed":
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
                "driftReportId": drift_rep.id,
                "overallDriftScore": psi_score,
                "threshold": job.psi_threshold,
                "retrainTriggered": True,
                "trainingRunId": run_id,
                "trainingStatus": run.status if run else "unknown",
                "registeredStaging": registered_info,
            }
            job.last_result_json = result_payload
            await db.commit()
            return {"status": job.last_status, **result_payload}

    return {"status": "completed", "trainingRunId": run_id}


async def run_due_jobs_tick() -> int:
    """Find all enabled ScheduledJobs due to run now and execute them."""
    now_ts = utc_now()
    async with database.AsyncSessionLocal() as db:
        res = await db.execute(
            select(ScheduledJob.id)
            .where(ScheduledJob.enabled.is_(True))
            .where((ScheduledJob.next_run_at.is_(None)) | (ScheduledJob.next_run_at <= now_ts))
        )
        due_ids = [r[0] for r in res.all()]

    for jid in due_ids:
        try:
            await run_scheduled_job_by_id(jid)
        except Exception as e:
            logger.exception(f"Scheduled job {jid} failed: {e}")
    return len(due_ids)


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

