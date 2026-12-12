"""
AutoSage Core Engine — SaaS Plans, Usage Metering & Billing Hooks Router (Task 3.2)
"""

import uuid
from fastapi import APIRouter, Depends, HTTPException, Header
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from models.orm_models import Organization, OrgSubscription, PlanTier, User, utc_now
from schemas import BillingWebhookRequest, CheckoutRequest, PlanUpgradeRequest
from services import auth_service, quota_service

router = APIRouter(prefix="/api/v1/billing", tags=["Billing & Quotas"])


@router.get("/plans", response_model=list)
async def list_plans(db: AsyncSession = Depends(get_db)):
    """Return available SaaS plan tiers (Free, Pro, Enterprise) and limits."""
    await quota_service.ensure_default_plans(db)
    res = await db.execute(select(PlanTier).order_by(PlanTier.price_monthly_usd.asc()))
    return [
        {
            "id": p.id,
            "name": p.name,
            "price_monthly_usd": p.price_monthly_usd,
            "max_csv_size_mb": p.max_csv_size_mb,
            "max_concurrent_deployments": p.max_concurrent_deployments,
            "max_monthly_training_runs": p.max_monthly_training_runs,
            "max_monthly_predictions": p.max_monthly_predictions,
            "max_monthly_bi_queries": p.max_monthly_bi_queries,
            "max_monthly_llm_tokens": p.max_monthly_llm_tokens,
            "features": p.features_json or {},
        }
        for p in res.scalars().all()
    ]


@router.get("/usage", response_model=dict)
async def get_org_usage(
    user: User = Depends(auth_service.get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return current month usage metrics and plan quota limits for the user's organization."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    plan = await quota_service.get_org_plan(db, user.org_id)
    totals = await quota_service.get_monthly_usage_totals(db, user.org_id)
    return {
        "org_id": user.org_id,
        "period": quota_service.current_period_ym(),
        "plan": {
            "id": plan.id,
            "name": plan.name,
            "price_monthly_usd": plan.price_monthly_usd,
            "limits": {
                "max_csv_size_mb": plan.max_csv_size_mb,
                "max_concurrent_deployments": plan.max_concurrent_deployments,
                "max_monthly_training_runs": plan.max_monthly_training_runs,
                "max_monthly_predictions": plan.max_monthly_predictions,
                "max_monthly_bi_queries": plan.max_monthly_bi_queries,
                "max_monthly_llm_tokens": plan.max_monthly_llm_tokens,
            },
            "features": plan.features_json or {},
        },
        "usage": totals,
    }


@router.post("/checkout", response_model=dict)
async def create_checkout_session(
    request: CheckoutRequest,
    user: User = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Generate a Stripe / LemonSqueezy checkout payload ready for hosted billing redirects."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    await quota_service.ensure_default_plans(db)
    plan = await db.get(PlanTier, request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan tier not found")

    session_id = f"cs_{request.provider}_{uuid.uuid4().hex[:16]}"
    checkout_url = (
        f"https://checkout.stripe.com/pay/{session_id}"
        if request.provider == "stripe"
        else f"https://autosage.lemonsqueezy.com/checkout/buy/{request.plan_id}?session={session_id}"
    )
    return {
        "session_id": session_id,
        "provider": request.provider,
        "plan_id": plan.id,
        "amount_usd": plan.price_monthly_usd,
        "checkout_url": checkout_url,
        "org_id": user.org_id,
    }


@router.post("/upgrade", response_model=dict)
async def upgrade_org_plan(
    request: PlanUpgradeRequest,
    user: User = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Switch or upgrade the organization's plan tier (admin only)."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    await quota_service.ensure_default_plans(db)
    plan = await db.get(PlanTier, request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")

    org = await db.get(Organization, user.org_id)
    if org:
        org.plan_tier = plan.id

    sub = (
        await db.execute(select(OrgSubscription).where(OrgSubscription.org_id == user.org_id))
    ).scalar_one_or_none()
    if not sub:
        sub = OrgSubscription(
            id=str(uuid.uuid4()),
            org_id=user.org_id,
            plan_id=plan.id,
            status="active",
            billing_provider=request.provider,
        )
        db.add(sub)
    else:
        sub.plan_id = plan.id
        sub.status = "active"
        sub.billing_provider = request.provider
        sub.updated_at = utc_now()
    await db.flush()

    return {"org_id": user.org_id, "plan_id": plan.id, "plan_name": plan.name, "status": "active"}


@router.post("/webhook", response_model=dict)
async def billing_webhook(
    request: BillingWebhookRequest,
    x_webhook_signature: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Stripe / LemonSqueezy webhook endpoint updating OrgSubscription & Organization.plan_tier."""
    await quota_service.ensure_default_plans(db)
    org = await db.get(Organization, request.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")
    plan = await db.get(PlanTier, request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan tier not found")

    sub = (
        await db.execute(select(OrgSubscription).where(OrgSubscription.org_id == org.id))
    ).scalar_one_or_none()
    if not sub:
        sub = OrgSubscription(
            id=str(uuid.uuid4()),
            org_id=org.id,
            plan_id=plan.id,
            status="active",
            billing_provider=request.provider,
            external_customer_id=request.external_customer_id,
            external_subscription_id=request.external_subscription_id,
        )
        db.add(sub)
    else:
        sub.plan_id = plan.id
        sub.billing_provider = request.provider
        sub.status = "canceled" if "cancel" in request.event_type else "active"
        if request.external_customer_id:
            sub.external_customer_id = request.external_customer_id
        if request.external_subscription_id:
            sub.external_subscription_id = request.external_subscription_id
        sub.updated_at = utc_now()

    org.plan_tier = "free" if sub.status == "canceled" else plan.id
    await db.flush()

    return {
        "received": True,
        "provider": request.provider,
        "org_id": org.id,
        "plan_tier": org.plan_tier,
        "status": sub.status,
    }

