"""
AutoSage Core Engine — SaaS Plan Tiers, Atomic Quota Reservations & Usage Metering (BE-03)
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, Optional
import uuid

from fastapi import HTTPException
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

import database
from models.orm_models import (
    Deployment,
    Organization,
    OrgSubscription,
    PlanTier,
    Project,
    UsageLedger,
    utc_now,
)

UPGRADE_URL = "/?modal=billing"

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


@dataclass(frozen=True)
class PlanSnapshot:
    id: str
    name: str
    price_monthly_usd: float
    max_csv_size_mb: int
    max_concurrent_deployments: int
    max_monthly_training_runs: int
    max_monthly_predictions: int
    max_monthly_bi_queries: int
    max_monthly_llm_tokens: int
    features_json: Dict[str, Any]


@dataclass
class QuotaReservation:
    ledger_id: Optional[str]
    org_id: Optional[str]
    metric: str
    quantity: float
    already_charged: bool = False
    committed: bool = False


_CACHE_LOCK = threading.Lock()
_ENSURED_DB_URLS: set[str] = set()
_PLAN_CACHE: dict[tuple[str, str], tuple[float, PlanSnapshot]] = {}
_ORG_PLAN_CACHE: dict[tuple[str, str], tuple[float, str]] = {}
_PLAN_CACHE_TTL_SECONDS = 300.0

_ASYNC_LOCKS_GUARD = threading.Lock()
_ASYNC_QUOTA_LOCKS: dict[tuple[int, str], asyncio.Lock] = {}


def _get_engine_cache_key(db: AsyncSession) -> str:
    bind = getattr(db, "bind", None) or database.engine
    return str(getattr(bind, "url", "default"))


def _get_quota_lock(org_id: str, metric: str, is_sqlite: bool) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    scope = "__sqlite_serial__" if is_sqlite else f"{org_id}:{metric}"
    key = (loop_id, scope)
    with _ASYNC_LOCKS_GUARD:
        lock = _ASYNC_QUOTA_LOCKS.get(key)
        if lock is None:
            if len(_ASYNC_QUOTA_LOCKS) > 4096:
                _ASYNC_QUOTA_LOCKS.clear()
            lock = asyncio.Lock()
            _ASYNC_QUOTA_LOCKS[key] = lock
        return lock


def invalidate_plan_cache(org_id: Optional[str] = None) -> None:
    """Clear cached PlanTier definitions and optional org->plan mapping."""
    with _CACHE_LOCK:
        _PLAN_CACHE.clear()
        if org_id is None:
            _ORG_PLAN_CACHE.clear()
            _ENSURED_DB_URLS.clear()
        else:
            for k in [k for k in _ORG_PLAN_CACHE if k[1] == org_id]:
                _ORG_PLAN_CACHE.pop(k, None)


def current_period_ym() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _to_plan_snapshot(p: PlanTier) -> PlanSnapshot:
    return PlanSnapshot(
        id=str(p.id),
        name=str(p.name),
        price_monthly_usd=float(p.price_monthly_usd or 0.0),
        max_csv_size_mb=int(p.max_csv_size_mb or 10),
        max_concurrent_deployments=int(p.max_concurrent_deployments or 2),
        max_monthly_training_runs=int(p.max_monthly_training_runs or 10),
        max_monthly_predictions=int(p.max_monthly_predictions or 5000),
        max_monthly_bi_queries=int(p.max_monthly_bi_queries or 200),
        max_monthly_llm_tokens=int(p.max_monthly_llm_tokens or 100000),
        features_json=dict(p.features_json or {}),
    )


async def ensure_default_plans(db: AsyncSession) -> None:
    db_key = _get_engine_cache_key(db)
    with _CACHE_LOCK:
        if db_key in _ENSURED_DB_URLS:
            return

    added = False
    for p in DEFAULT_PLANS:
        existing = await db.get(PlanTier, p["id"])
        if not existing:
            db.add(PlanTier(**p))
            added = True
    if added:
        await db.flush()

    now = time.monotonic()
    with _CACHE_LOCK:
        _ENSURED_DB_URLS.add(db_key)
        for p in DEFAULT_PLANS:
            snap = PlanSnapshot(
                id=p["id"],
                name=p["name"],
                price_monthly_usd=float(p["price_monthly_usd"]),
                max_csv_size_mb=int(p["max_csv_size_mb"]),
                max_concurrent_deployments=int(p["max_concurrent_deployments"]),
                max_monthly_training_runs=int(p["max_monthly_training_runs"]),
                max_monthly_predictions=int(p["max_monthly_predictions"]),
                max_monthly_bi_queries=int(p["max_monthly_bi_queries"]),
                max_monthly_llm_tokens=int(p["max_monthly_llm_tokens"]),
                features_json=dict(p["features_json"]),
            )
            _PLAN_CACHE[(db_key, p["id"])] = (now, snap)


async def get_org_plan(db: AsyncSession, org_id: str) -> PlanSnapshot:
    await ensure_default_plans(db)
    db_key = _get_engine_cache_key(db)
    now = time.monotonic()

    with _CACHE_LOCK:
        cached_org = _ORG_PLAN_CACHE.get((db_key, org_id))
        if cached_org and (now - cached_org[0]) < 30.0:
            cached_plan = _PLAN_CACHE.get((db_key, cached_org[1]))
            if cached_plan and (now - cached_plan[0]) < _PLAN_CACHE_TTL_SECONDS:
                return cached_plan[1]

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

    with _CACHE_LOCK:
        _ORG_PLAN_CACHE[(db_key, org_id)] = (now, plan_id)
        cached_plan = _PLAN_CACHE.get((db_key, plan_id))
        if cached_plan and (now - cached_plan[0]) < _PLAN_CACHE_TTL_SECONDS:
            return cached_plan[1]

    plan = await db.get(PlanTier, plan_id)
    if not plan:
        plan = await db.get(PlanTier, "free")
    assert plan is not None
    snap = _to_plan_snapshot(plan)
    with _CACHE_LOCK:
        _PLAN_CACHE[(db_key, snap.id)] = (now, snap)
    return snap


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

    dep_count_res = await db.execute(
        select(func.count(Deployment.id))
        .join(Project, Deployment.project_id == Project.id)
        .where(Project.org_id == org_id)
        .where(Deployment.status == "active")
    )
    totals["active_deployments"] = float(dep_count_res.scalar() or 0)
    return totals


def _build_quota_http_exception(
    plan: PlanSnapshot,
    metric: str,
    current: float,
    *,
    file_size_bytes: Optional[int] = None,
) -> HTTPException:
    if metric == "csv_size" and file_size_bytes is not None:
        return HTTPException(
            status_code=402,
            detail={
                "error": "quota_exceeded",
                "metric": "max_csv_size_mb",
                "plan": plan.id,
                "limit": plan.max_csv_size_mb,
                "current_mb": round(file_size_bytes / (1024 * 1024), 2),
                "message": f"File exceeds {plan.name} limit of {plan.max_csv_size_mb} MB. Upgrade to Pro or Enterprise.",
                "upgrade_url": UPGRADE_URL,
            },
        )
    if metric == "active_deployments":
        return HTTPException(
            status_code=402,
            detail={
                "error": "quota_exceeded",
                "metric": "max_concurrent_deployments",
                "plan": plan.id,
                "limit": plan.max_concurrent_deployments,
                "current": int(current),
                "message": f"Active deployments limit ({plan.max_concurrent_deployments}) reached on {plan.name}. Upgrade to deploy more models.",
                "upgrade_url": UPGRADE_URL,
            },
        )
    if metric == "training_runs":
        return HTTPException(
            status_code=429,
            detail={
                "error": "quota_exceeded",
                "metric": "max_monthly_training_runs",
                "plan": plan.id,
                "limit": plan.max_monthly_training_runs,
                "current": int(current),
                "message": f"Monthly training runs limit ({plan.max_monthly_training_runs}) reached on {plan.name}.",
                "upgrade_url": UPGRADE_URL,
            },
        )
    if metric == "predictions":
        return HTTPException(
            status_code=429,
            detail={
                "error": "quota_exceeded",
                "metric": "max_monthly_predictions",
                "plan": plan.id,
                "limit": plan.max_monthly_predictions,
                "current": int(current),
                "message": f"Monthly prediction quota ({plan.max_monthly_predictions}) reached on {plan.name}.",
                "upgrade_url": UPGRADE_URL,
            },
        )
    if metric == "bi_queries":
        return HTTPException(
            status_code=429,
            detail={
                "error": "quota_exceeded",
                "metric": "max_monthly_bi_queries",
                "plan": plan.id,
                "limit": plan.max_monthly_bi_queries,
                "current": int(current),
                "message": f"Monthly BI query quota ({plan.max_monthly_bi_queries}) reached on {plan.name}.",
                "upgrade_url": UPGRADE_URL,
            },
        )
    if metric == "llm_tokens":
        return HTTPException(
            status_code=429,
            detail={
                "error": "quota_exceeded",
                "metric": "max_monthly_llm_tokens",
                "plan": plan.id,
                "limit": plan.max_monthly_llm_tokens,
                "current": int(current),
                "message": f"Monthly LLM token quota ({plan.max_monthly_llm_tokens}) reached on {plan.name}.",
                "upgrade_url": UPGRADE_URL,
            },
        )
    raise ValueError(f"Unsupported quota metric: {metric}")


def _limit_for_metric(plan: PlanSnapshot, metric: str) -> Optional[int]:
    return {
        "active_deployments": int(plan.max_concurrent_deployments),
        "training_runs": int(plan.max_monthly_training_runs),
        "predictions": int(plan.max_monthly_predictions),
        "bi_queries": int(plan.max_monthly_bi_queries),
        "llm_tokens": int(plan.max_monthly_llm_tokens),
    }.get(metric)


async def enforce_quota(
    db: AsyncSession,
    org_id: Optional[str],
    metric: str,
    *,
    file_size_bytes: Optional[int] = None,
    increment: float = 1.0,
) -> None:
    """Check plan limits for an organization cleanly without redundant plan queries."""
    if not org_id:
        return

    plan = await get_org_plan(db, org_id)
    if metric == "csv_size" and file_size_bytes is not None:
        max_bytes = int(plan.max_csv_size_mb) * 1024 * 1024
        if file_size_bytes > max_bytes:
            raise _build_quota_http_exception(plan, "csv_size", 0, file_size_bytes=file_size_bytes)
        return

    limit = _limit_for_metric(plan, metric)
    if limit is None:
        return

    totals = await get_monthly_usage_totals(db, org_id)
    current = float(totals.get(metric, 0.0))
    if int(current) + int(increment) > int(limit):
        raise _build_quota_http_exception(plan, metric, current)


async def reserve_quota(
    org_id: Optional[str],
    metric: str,
    *,
    quantity: float = 1.0,
    project_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[QuotaReservation]:
    """
    Atomically reserve billable quota inside a short committed DB transaction BEFORE executing work.
    Eliminates TOCTOU check-then-act races and prevents double-charging retries with the same Idempotency-Key.
    """
    if not org_id:
        return None

    clean_idem = (idempotency_key or "").strip()[:128] or None
    is_sqlite = bool(getattr(database, "_is_sqlite", True))
    lock = _get_quota_lock(org_id, metric, is_sqlite)
    ym = current_period_ym()

    async with lock:
        async with database.AsyncSessionLocal() as qdb:
            # Lock the org row on PostgreSQL so multi-worker bursts serialize on quota checks
            org_stmt = select(Organization).where(Organization.id == org_id)
            if not is_sqlite:
                org_stmt = org_stmt.with_for_update()
            await qdb.execute(org_stmt)

            plan = await get_org_plan(qdb, org_id)

            if clean_idem:
                existing_rows = (
                    await qdb.execute(
                        select(UsageLedger)
                        .where(UsageLedger.org_id == org_id)
                        .where(UsageLedger.period_ym == ym)
                        .where(UsageLedger.metric == metric)
                        .order_by(UsageLedger.created_at.desc())
                        .limit(50)
                    )
                ).scalars().all()
                for row in existing_rows:
                    if (row.metadata_json or {}).get("idempotency_key") == clean_idem:
                        return QuotaReservation(
                            ledger_id=row.id,
                            org_id=org_id,
                            metric=metric,
                            quantity=float(row.quantity or quantity),
                            already_charged=True,
                            committed=True,
                        )

            limit = _limit_for_metric(plan, metric)
            if limit is not None:
                cur_res = await qdb.execute(
                    select(func.coalesce(func.sum(UsageLedger.quantity), 0.0))
                    .where(UsageLedger.org_id == org_id)
                    .where(UsageLedger.period_ym == ym)
                    .where(UsageLedger.metric == metric)
                )
                current = float(cur_res.scalar() or 0.0)
                if current + float(quantity) > float(limit):
                    raise _build_quota_http_exception(plan, metric, current)

            res_id = str(uuid.uuid4())
            meta_payload = dict(metadata or {})
            meta_payload["reservation_status"] = "reserved"
            if clean_idem:
                meta_payload["idempotency_key"] = clean_idem

            ledger_entry = UsageLedger(
                id=res_id,
                org_id=org_id,
                project_id=project_id,
                period_ym=ym,
                metric=metric,
                quantity=float(quantity),
                metadata_json=meta_payload,
                created_at=utc_now(),
            )
            qdb.add(ledger_entry)
            await qdb.commit()
            return QuotaReservation(
                ledger_id=res_id,
                org_id=org_id,
                metric=metric,
                quantity=float(quantity),
                already_charged=False,
                committed=False,
            )


async def commit_quota(
    reservation: Optional[QuotaReservation],
    *,
    actual_quantity: Optional[float] = None,
) -> None:
    """Finalize a quota reservation cleanly (optionally adjusting to actual metered quantity)."""
    if reservation is None or reservation.already_charged or reservation.committed or not reservation.ledger_id:
        return
    async with database.AsyncSessionLocal() as qdb:
        row = await qdb.get(UsageLedger, reservation.ledger_id)
        if row is not None:
            meta = dict(row.metadata_json or {})
            meta["reservation_status"] = "committed"
            row.metadata_json = meta
            if actual_quantity is not None:
                row.quantity = float(actual_quantity)
            await qdb.commit()
    reservation.committed = True


async def release_quota(reservation: Optional[QuotaReservation]) -> None:
    """Release an uncommitted quota reservation when the protected operation fails."""
    if reservation is None or reservation.already_charged or reservation.committed or not reservation.ledger_id:
        return
    async with database.AsyncSessionLocal() as qdb:
        await qdb.execute(delete(UsageLedger).where(UsageLedger.id == reservation.ledger_id))
        await qdb.commit()
    reservation.committed = False


async def record_deployment_prediction_stats(
    db: AsyncSession,
    deployment_id: str,
    added_count: int,
    total_latency_ms: float,
) -> tuple[int, float]:
    """Atomically increment Deployment prediction count & running avg latency without lost updates."""
    cnt = max(0, int(added_count))
    lat = float(total_latency_ms or 0.0)
    if cnt == 0:
        dep = await db.get(Deployment, deployment_id)
        return (int(dep.total_predictions or 0), float(dep.avg_latency_ms or 0.0)) if dep else (0, 0.0)

    prev_total_col = func.coalesce(Deployment.total_predictions, 0)
    prev_avg_col = func.coalesce(Deployment.avg_latency_ms, 0.0)
    new_total_expr = prev_total_col + cnt

    await db.execute(
        update(Deployment)
        .where(Deployment.id == deployment_id)
        .values(
            total_predictions=new_total_expr,
            avg_latency_ms=func.round((prev_avg_col * prev_total_col + lat) / new_total_expr, 2),
        )
    )
    await db.flush()
    row = (
        await db.execute(
            select(Deployment.total_predictions, Deployment.avg_latency_ms).where(Deployment.id == deployment_id)
        )
    ).first()
    if row:
        return int(row[0] or 0), float(row[1] or 0.0)
    return cnt, round(lat / cnt, 2)
