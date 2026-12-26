"""
AutoSage Core Engine — Governance & Model Registry Service
Provides shared helpers for Model Cards, Promotion Gates, Audit Logs, and Registry serialization.
"""

import uuid
from typing import Optional, Dict, Any, List

from sqlalchemy.ext.asyncio import AsyncSession

from models.orm_models import (
    ModelArtifact,
    TrainingRun,
    RegisteredModel,
    ModelVersion,
    GovernanceAuditLog,
    utc_now,
)


def primary_metric_for_problem(problem_type: Optional[str]) -> str:
    if problem_type == "regression":
        return "r2"
    if problem_type == "clustering":
        return "silhouette"
    return "accuracy"


def build_model_card(
    artifact: ModelArtifact,
    run: Optional[TrainingRun] = None,
    registered_model_name: str = "",
) -> Dict[str, Any]:
    """Build a structured Governance Model Card capturing lineage, metrics, and risk checks."""
    primary_metric = primary_metric_for_problem(artifact.problem_type)
    metrics = dict(artifact.metrics_json or {})
    return {
        "modelName": registered_model_name or artifact.name,
        "algorithm": artifact.algorithm,
        "framework": artifact.framework or "sklearn",
        "artifactFormat": artifact.artifact_format or "joblib",
        "problemType": artifact.problem_type,
        "primaryMetric": primary_metric,
        "primaryScore": metrics.get(primary_metric, artifact.test_score),
        "targetColumn": run.target_column if run else None,
        "featureColumns": (run.feature_columns or []) if run else [],
        "featureCount": len(run.feature_columns or []) if run else 0,
        "cvScore": artifact.cv_score,
        "cvStd": artifact.cv_std,
        "trainScore": artifact.train_score,
        "testScore": artifact.test_score,
        "fitTimeMs": artifact.fit_time_ms,
        "isOverfit": bool(artifact.is_overfit),
        "overfitDelta": round(float(artifact.train_score or 0.0) - float(artifact.test_score or 0.0), 4),
        "hasExplainability": bool(artifact.explainability_json),
        "datasetId": run.dataset_id if run else None,
        "trainingRunId": run.id if run else None,
        "mlflowRunId": artifact.mlflow_run_id,
    }


def evaluate_promotion_gates(
    version: ModelVersion,
    current_prod: Optional[ModelVersion] = None,
) -> Dict[str, Any]:
    """
    Evaluate governance gates required before promoting a version to Production.
    Returns check outcomes, challenger-vs-champion metric delta, and blocking failure reasons.
    """
    card = version.model_card_json or {}
    primary_metric = card.get("primaryMetric") or primary_metric_for_problem(card.get("problemType"))
    raw_cand = (version.metrics_json or {}).get(primary_metric)
    if raw_cand is None:
        raw_cand = card.get("testScore")
    candidate_score = float(raw_cand) if raw_cand is not None else 0.0

    is_overfit = bool(card.get("isOverfit", False))
    is_approved = bool(version.is_approved)

    champion_score: Optional[float] = None
    delta_vs_champion: Optional[float] = None
    beats_or_matches_champion = True
    if current_prod is not None and current_prod.id != version.id:
        prod_card = current_prod.model_card_json or {}
        raw_champ = (current_prod.metrics_json or {}).get(primary_metric)
        if raw_champ is None:
            raw_champ = prod_card.get("testScore")
        champion_score = float(raw_champ) if raw_champ is not None else 0.0
        delta_vs_champion = round(candidate_score - champion_score, 4)
        beats_or_matches_champion = delta_vs_champion >= -0.02

    checks = {
        "approvalGate": {
            "passed": is_approved,
            "message": "Reviewer sign-off recorded." if is_approved else "Requires explicit reviewer approval before Production.",
        },
        "overfitGate": {
            "passed": not is_overfit,
            "message": "Train/test gap is within healthy threshold." if not is_overfit else "Model flagged as overfit (train score substantially exceeds test score).",
        },
        "championComparison": {
            "passed": beats_or_matches_champion,
            "primaryMetric": primary_metric,
            "candidateScore": round(candidate_score, 4),
            "championScore": round(champion_score, 4) if champion_score is not None else None,
            "delta": delta_vs_champion,
            "message": (
                f"{primary_metric}: {candidate_score:.4f} vs champion {champion_score:.4f} ({delta_vs_champion:+.4f})"
                if champion_score is not None
                else f"No active Production champion; candidate {primary_metric}={candidate_score:.4f}"
            ),
        },
    }

    failed_gates: List[str] = []
    if not is_approved:
        failed_gates.append("approvalGate: reviewer approval is required before promoting to production")
    if is_overfit:
        failed_gates.append("overfitGate: model is flagged as overfit")
    if not beats_or_matches_champion and delta_vs_champion is not None:
        failed_gates.append(
            f"championComparison: candidate regresses champion by {delta_vs_champion:+.4f} on {primary_metric} (threshold >= -0.02)"
        )

    return {
        "passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "checks": checks,
    }


def record_audit_log(
    db: AsyncSession,
    project_id: str,
    entity_type: str,
    entity_id: str,
    action: str,
    actor: str = "system",
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> GovernanceAuditLog:
    entry = GovernanceAuditLog(
        id=str(uuid.uuid4()),
        project_id=project_id,
        entity_type=entity_type,
        entity_id=entity_id,
        action=action,
        actor=actor or "system",
        from_stage=from_stage,
        to_stage=to_stage,
        details_json=details or {},
        created_at=utc_now(),
    )
    db.add(entry)
    return entry


def serialize_version(v: ModelVersion) -> Dict[str, Any]:
    return {
        "id": v.id,
        "registeredModelId": v.registered_model_id,
        "projectId": v.project_id,
        "trainingRunId": v.training_run_id,
        "modelArtifactId": v.model_artifact_id,
        "version": v.version,
        "stage": v.stage,
        "algorithm": v.algorithm,
        "framework": v.framework,
        "metrics": v.metrics_json or {},
        "params": v.params_json or {},
        "modelCard": v.model_card_json or {},
        "isApproved": bool(v.is_approved),
        "approvedBy": v.approved_by,
        "registeredBy": getattr(v, "registered_by", None),
        "approvedAt": v.approved_at.isoformat() if v.approved_at else None,
        "promotedBy": v.promoted_by,
        "promotedAt": v.promoted_at.isoformat() if v.promoted_at else None,
        "deploymentId": v.deployment_id,
        "notes": v.notes,
        "createdAt": v.created_at.isoformat() if v.created_at else None,
    }


def serialize_registered_model(rm: RegisteredModel, versions: List[ModelVersion]) -> Dict[str, Any]:
    ordered = sorted(versions, key=lambda x: x.version, reverse=True)
    return {
        "id": rm.id,
        "projectId": rm.project_id,
        "name": rm.name,
        "description": rm.description,
        "modelType": rm.model_type,
        "currentStagingVersionId": rm.current_staging_version_id,
        "currentProductionVersionId": rm.current_production_version_id,
        "createdAt": rm.created_at.isoformat() if rm.created_at else None,
        "updatedAt": rm.updated_at.isoformat() if rm.updated_at else None,
        "versions": [serialize_version(v) for v in ordered],
    }


def serialize_audit_log(entry: GovernanceAuditLog) -> Dict[str, Any]:
    return {
        "id": entry.id,
        "projectId": entry.project_id,
        "entityType": entry.entity_type,
        "entityId": entry.entity_id,
        "action": entry.action,
        "actor": entry.actor,
        "fromStage": entry.from_stage,
        "toStage": entry.to_stage,
        "details": entry.details_json or {},
        "createdAt": entry.created_at.isoformat() if entry.created_at else None,
    }
