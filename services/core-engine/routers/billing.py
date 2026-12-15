"""
AutoSage Core Engine — SaaS Plans, Usage Metering & Billing Hooks Router (Task 3.2)
Enforces real HMAC webhook signature verification, live Stripe Checkout creation when configured,
and environment-gated manual upgrades (disabled in production without billing verification).
"""

import hashlib
import hmac
import json
import uuid
import httpx
from fastapi import APIRouter, Depends, HTTPException, Header, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import Organization, OrgSubscription, PlanTier, User, utc_now
from schemas import BillingWebhookRequest, CheckoutRequest, PlanUpgradeRequest
from services import auth_service, quota_service

router = APIRouter(prefix="/api/v1/billing", tags=["Billing & Quotas"])


def _verify_webhook_hmac(provider: str, raw_body: bytes, signature: str | None) -> None:
    """Strictly verify Stripe or LemonSqueezy HMAC-SHA256 webhook signatures."""
    secret = (
        settings.STRIPE_WEBHOOK_SECRET if provider == "stripe" else settings.LEMONSQUEEZY_WEBHOOK_SECRET
    ).strip()
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Webhook secret for '{provider}' is not configured on this server.",
        )
    if not signature or not signature.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing webhook signature header.",
        )

    sig_clean = signature.strip()
    if provider == "stripe" and "t=" in sig_clean and "v1=" in sig_clean:
        ts = ""
        v1_sigs: list[str] = []
        for item in sig_clean.split(","):
            if "=" not in item:
                continue
            k, v = item.strip().split("=", 1)
            k, v = k.strip(), v.strip()
            if k == "t":
                ts = v
            elif k == "v1" and v:
                v1_sigs.append(v)
        signed_payload = f"{ts}.".encode("utf-8") + raw_body
        expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        if not ts or not v1_sigs or not any(hmac.compare_digest(expected, v) for v in v1_sigs):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Stripe webhook signature")
        return

    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    provided = sig_clean.removeprefix("sha256=")
    if not hmac.compare_digest(expected, provided):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid webhook signature")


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
    """Create a real hosted Stripe Checkout session when STRIPE_API_KEY is configured."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    await quota_service.ensure_default_plans(db)
    plan = await db.get(PlanTier, request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan tier not found")

    if request.provider == "stripe":
        stripe_key = (settings.STRIPE_API_KEY or "").strip()
        if not stripe_key:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Live Stripe checkout is not configured (set STRIPE_API_KEY).",
            )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.stripe.com/v1/checkout/sessions",
                auth=(stripe_key, ""),
                data={
                    "mode": "subscription",
                    "success_url": request.success_url or f"{settings.PUBLIC_API_URL}/?checkout=success",
                    "cancel_url": request.cancel_url or f"{settings.PUBLIC_API_URL}/?checkout=cancel",
                    "client_reference_id": user.org_id,
                    "line_items[0][price_data][currency]": "usd",
                    "line_items[0][price_data][product_data][name]": f"AutoSage {plan.name}",
                    "line_items[0][price_data][unit_amount]": str(int(round(plan.price_monthly_usd * 100))),
                    "line_items[0][price_data][recurring][interval]": "month",
                    "line_items[0][quantity]": "1",
                    "metadata[org_id]": user.org_id,
                    "metadata[plan_id]": plan.id,
                },
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Stripe checkout creation failed: {resp.text[:300]}")
        data = resp.json()
        return {
            "session_id": data.get("id"),
            "provider": "stripe",
            "plan_id": plan.id,
            "amount_usd": plan.price_monthly_usd,
            "checkout_url": data.get("url"),
            "org_id": user.org_id,
        }

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Hosted checkout for provider '{request.provider}' requires live billing API credentials.",
    )


@router.post("/upgrade", response_model=dict)
async def upgrade_org_plan(
    request: PlanUpgradeRequest,
    user: User = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Switch org plan directly in development/test mode; disabled in production without signed webhook."""
    if settings.ENV == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Direct plan upgrades without payment verification are disabled in production; complete billing checkout.",
        )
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
    raw_req: Request,
    stripe_signature: str | None = Header(default=None),
    x_signature: str | None = Header(default=None),
    x_webhook_signature: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
):
    """HMAC-verified Stripe / LemonSqueezy webhook updating OrgSubscription & Organization.plan_tier."""
    raw_body = await raw_req.body()
    try:
        payload_dict = json.loads(raw_body.decode("utf-8"))
        # Support native Stripe nested event envelope alongside flat BillingWebhookRequest payloads
        if (
            isinstance(payload_dict, dict)
            and "type" in payload_dict
            and isinstance(payload_dict.get("data"), dict)
            and isinstance(payload_dict["data"].get("object"), dict)
            and "org_id" not in payload_dict
        ):
            obj = payload_dict["data"]["object"]
            meta = obj.get("metadata") or {}
            ev_type = str(payload_dict.get("type") or "checkout.session.completed")
            if ev_type == "customer.subscription.deleted":
                ev_type = "subscription.canceled"
            normalized = {
                "provider": "stripe",
                "event_type": ev_type,
                "org_id": meta.get("org_id") or obj.get("client_reference_id") or "",
                "plan_id": meta.get("plan_id") or "free",
                "external_customer_id": obj.get("customer"),
                "external_subscription_id": obj.get("subscription") or obj.get("id"),
            }
            request = BillingWebhookRequest(**normalized)
        else:
            request = BillingWebhookRequest(**payload_dict)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid webhook JSON payload: {e}")

    sig_header = stripe_signature or x_signature or x_webhook_signature
    _verify_webhook_hmac(request.provider, raw_body, sig_header)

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
