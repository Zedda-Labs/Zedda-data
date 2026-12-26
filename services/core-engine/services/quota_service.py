"""
AutoSage Core Engine — SaaS Plan Tiers, Usage Metering & Quota Enforcement (Task 3.2)
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from models.orm_models import (
    Deployment,
    Organization,
    OrgSubscription,
    PlanTier,
    Project,
    UsageLedger,
    utc_now,
)

DEFAULT_PLANS = [
    {
        "id": "free",
        "name": "Free Starter",
        "price_monthly_usd": 0.0,
        "max_csv_size_mb": 10,
        "max_concurrent_deployments": 2,
        "max_monthly_training_runs": 10,
        "max_monthly_predictions": 5000,
        "max_monthly_bi_queries": 200,
        "max_monthly_llm_tokens": 100000,
        "features_json": {
            "automl": True,
            "bi_studio": True,
            "optuna_hpo": False,
            "scheduled_retrain": False,
            "sso_rbac": False,
        },
    },
    {
        "id": "pro",
        "name": "Pro Team",
        "price_monthly_usd": 49.0,
        "max_csv_size_mb": 250,
        "max_concurrent_deployments": 25,
        "max_monthly_training_runs": 500,
        "max_monthly_predictions": 500000,
        "max_monthly_bi_queries": 10000,
        "max_monthly_llm_tokens": 5000000,
        "features_json": {
            "automl": True,
            "bi_studio": True,
            "optuna_hpo": True,
            "scheduled_retrain": True,
            "sso_rbac": True,
        },
    },
    {
        "id": "enterprise",
        "name": "Enterprise AI",
        "price_monthly_usd": 299.0,
        "max_csv_size_mb": 2048,
        "max_concurrent_deployments": 500,
        "max_monthly_training_runs": 10000,
        "max_monthly_predictions": 50000000,
        "max_monthly_bi_queries": 500000,
        "max_monthly_llm_tokens": 100000000,
        "features_json": {
            "automl": True,
            "bi_studio": True,
            "optuna_hpo": True,
            "scheduled_retrain": True,
            "sso_rbac": True,
            "dedicated_workers": True,
        },
    },
]


def current_period_ym() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


async def ensure_default_plans(db: AsyncSession) -> None:
    for p in DEFAULT_PLANS:
        existing = await db.get(PlanTier, p["id"])
        if not existing:
            db.add(PlanTier(**p))
    await db.flush()


async def get_org_plan(db: AsyncSession, org_id: str) -> PlanTier:
    await ensure_default_plans(db)
    sub = (
        await db.execute(select(OrgSubscription).where(OrgSubscription.org_id == org_id))
    ).scalar_one_or_none()
    plan_id = sub.plan_id if sub else None
    if not plan_id:
        org = await db.get(Organization, org_id)
        plan_id = org.plan_tier if org and org.plan_tier else "free"
        if not sub:
            sub = OrgSubscription(org_id=org_id, plan_id=plan_id, status="active", billing_provider="manual")
            db.add(sub)
            await db.flush()
    plan = await db.get(PlanTier, plan_id)
    if not plan:
        plan = await db.get(PlanTier, "free")
    return plan


async def record_usage(
    db: AsyncSession,
    org_id: Optional[str],
    metric: str,
    quantity: float,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    if not org_id:
        return
    entry = UsageLedger(
        org_id=org_id,
        project_id=project_id,
        period_ym=current_period_ym(),
        metric=metric,
        quantity=float(quantity),
        metadata_json=metadata or {},
        created_at=utc_now(),
    )
    db.add(entry)
    await db.flush()


async def get_monthly_usage_totals(db: AsyncSession, org_id: str, period_ym: Optional[str] = None) -> Dict[str, float]:
    ym = period_ym or current_period_ym()
    res = await db.execute(
        select(UsageLedger.metric, func.coalesce(func.sum(UsageLedger.quantity), 0.0))
        .where(UsageLedger.org_id == org_id)
        .where(UsageLedger.period_ym == ym)
        .group_by(UsageLedger.metric)
    )
    totals: Dict[str, float] = {
        "rows_ingested": 0.0,
        "training_minutes": 0.0,
        "training_runs": 0.0,
        "predictions": 0.0,
        "bi_queries": 0.0,
        "llm_tokens": 0.0,
    }
    for metric, qty in res.all():
        totals[str(metric)] = float(qty or 0.0)

    # Active concurrent deployments across org's projects
    dep_count_res = await db.execute(
        select(func.count(Deployment.id))
        .join(Project, Deployment.project_id == Project.id)
        .where(Project.org_id == org_id)
        .where(Deployment.status == "active")
    )
    totals["active_deployments"] = float(dep_count_res.scalar() or 0)
    return totals


async def enforce_quota(
    db: AsyncSession,
    org_id: Optional[str],
    metric: str,
    *,
    file_size_bytes: Optional[int] = None,
    increment: float = 1.0,
) -> None:
    """
    Check plan limits for an organization. Raises HTTP 402 (plan limit) or 429 (monthly quota)
    with a structured upgrade payload when exceeded.
    Skipped cleanly when org_id is None (legacy local single-user projects).
    """
    if not org_id:
        return

    plan = await get_org_plan(db, org_id)
    totals = await get_monthly_usage_totals(db, org_id)

    if metric == "csv_size" and file_size_bytes is not None:
        max_bytes = int(plan.max_csv_size_mb) * 1024 * 1024
        if file_size_bytes > max_bytes:
            raise HTTPException(
                status_code=402,
                detail={
                    "error": "quota_exceeded",
                    "metric": "max_csv_size_mb",
                    "plan": plan.id,
                    "limit": plan.max_csv_size_mb,
                    "current_mb": round(file_size_bytes / (1024 * 1024), 2),
                    "message": f"File exceeds {plan.name} limit of {plan.max_csv_size_mb} MB. Upgrade to Pro or Enterprise.",
                    "upgrade_url": "/settings/billing",
                },
            )

    elif metric == "active_deployments":
        current = int(totals.get("active_deployments", 0))
        if current + int(increment) > int(plan.max_concurrent_deployments):
            raise HTTPException(
                status_code=402,
                detail={
                    "error": "quota_exceeded",
                    "metric": "max_concurrent_deployments",
                    "plan": plan.id,
                    "limit": plan.max_concurrent_deployments,
                    "current": current,
                    "message": f"Active deployments limit ({plan.max_concurrent_deployments}) reached on {plan.name}. Upgrade to deploy more models.",
                    "upgrade_url": "/settings/billing",
                },
            )

    elif metric == "training_runs":
        current = int(totals.get("training_runs", 0))
        if current + int(increment) > int(plan.max_monthly_training_runs):
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "quota_exceeded",
                    "metric": "max_monthly_training_runs",
                    "plan": plan.id,
                    "limit": plan.max_monthly_training_runs,
                    "current": current,
                    "message": f"Monthly training runs limit ({plan.max_monthly_training_runs}) reached on {plan.name}.",
                    "upgrade_url": "/settings/billing",
                },
            )

    elif metric == "predictions":
        current = int(totals.get("predictions", 0))
        if current + int(increment) > int(plan.max_monthly_predictions):
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "quota_exceeded",
                    "metric": "max_monthly_predictions",
                    "plan": plan.id,
                    "limit": plan.max_monthly_predictions,
                    "current": current,
                    "message": f"Monthly prediction quota ({plan.max_monthly_predictions}) reached on {plan.name}.",
                    "upgrade_url": "/settings/billing",
                },
            )

    elif metric == "bi_queries":
        current = int(totals.get("bi_queries", 0))
        if current + int(increment) > int(plan.max_monthly_bi_queries):
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "quota_exceeded",
                    "metric": "max_monthly_bi_queries",
                    "plan": plan.id,
                    "limit": plan.max_monthly_bi_queries,
                    "current": current,
                    "message": f"Monthly BI query quota ({plan.max_monthly_bi_queries}) reached on {plan.name}.",
                    "upgrade_url": "/settings/billing",
                },
            )

    elif metric == "llm_tokens":
        current = int(totals.get("llm_tokens", 0))
        if current + int(increment) > int(plan.max_monthly_llm_tokens):
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "quota_exceeded",
                    "metric": "max_monthly_llm_tokens",
                    "plan": plan.id,
                    "limit": plan.max_monthly_llm_tokens,
                    "current": current,
                    "message": f"Monthly LLM token quota ({plan.max_monthly_llm_tokens}) reached on {plan.name}.",
                    "upgrade_url": "/settings/billing",
                },
            )

