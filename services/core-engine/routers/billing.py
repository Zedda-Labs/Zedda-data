"""
AutoSage Core Engine — SaaS Plans, Usage Metering & Billing Hooks Router (Task 3.2)
Enforces real HMAC webhook signature verification, live Stripe Checkout creation when configured,
and environment-gated manual upgrades (disabled in production without billing verification).
"""

import hashlib
import hmac
import json
import time
from typing import Optional
import uuid
from urllib.parse import urlparse
import httpx
from fastapi import APIRouter, Depends, HTTPException, Header, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from database import get_db
from models.orm_models import BillingWebhookEvent, Organization, OrgSubscription, PlanTier, utc_now
from schemas import BillingWebhookRequest, CheckoutRequest, PlanUpgradeRequest
from services import auth_service, quota_service

router = APIRouter(prefix="/api/v1/billing", tags=["Billing & Quotas"])

_STRIPE_TOLERANCE_SECONDS = 300

_STRIPE_ALLOWED_EVENTS = frozenset({
    "checkout.session.completed",
    "checkout.session.async_payment_succeeded",
    "checkout.session.async_payment_failed",
    "customer.subscription.created",
    "customer.subscription.updated",
    "customer.subscription.deleted",
    "customer.subscription.paused",
    "invoice.payment_failed",
    "subscription.canceled",
})

_LEMON_ALLOWED_EVENTS = frozenset({
    "order_created",
    "subscription_created",
    "subscription_updated",
    "subscription_cancelled",
    "subscription_expired",
    "subscription_payment_failed",
    "subscription_paused",
})


def _normalize_origin(raw_url: str) -> tuple[str, str]:
    parsed = urlparse((raw_url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if not port:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, f"{host}:{port}" if (host and port) else host


def _validate_checkout_redirect_url(url: Optional[str], default_url: str, field_name: str) -> str:
    candidate = (url or default_url or "").strip()
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail=f"Invalid checkout {field_name}")

    trusted_origins = {
        _normalize_origin(origin)
        for origin in [settings.PUBLIC_API_URL, *settings.cors_origins_list]
        if origin and "://" in origin
    }
    if _normalize_origin(candidate) not in trusted_origins:
        raise HTTPException(
            status_code=400,
            detail=f"Untrusted checkout {field_name} origin; redirect URL must match configured platform origins",
        )
    return candidate


def _verify_webhook_hmac(provider: str, raw_body: bytes, signature: str | None) -> None:
    """Strictly verify provider-specific webhook signatures without raw-HMAC Stripe fallback."""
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
            detail=f"Missing {provider} webhook signature header.",
        )

    sig_clean = signature.strip()
    if provider == "stripe":
        ts_str = ""
        v1_sigs: list[str] = []
        for item in sig_clean.split(","):
            if "=" not in item:
                continue
            k, v = item.strip().split("=", 1)
            k, v = k.strip(), v.strip()
            if k == "t":
                ts_str = v
            elif k == "v1" and v:
                v1_sigs.append(v)

        if not ts_str or not ts_str.isdigit() or not v1_sigs:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Malformed Stripe webhook signature header (expected t=<unix_ts>,v1=<hmac>)",
            )
        ts_val = int(ts_str)
        now_val = int(time.time())
        if abs(now_val - ts_val) > _STRIPE_TOLERANCE_SECONDS:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Expired or invalid Stripe webhook timestamp",
            )

        signed_payload = f"{ts_str}.".encode("utf-8") + raw_body
        expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        if not any(hmac.compare_digest(expected, v) for v in v1_sigs):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Stripe webhook signature")
        return

    if provider == "lemonsqueezy":
        expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        provided = sig_clean.removeprefix("sha256=")
        if not hmac.compare_digest(expected, provided):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid LemonSqueezy webhook signature")
        return

    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported billing provider")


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
    user: auth_service.AuthContext = Depends(auth_service.get_current_user),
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
    user: auth_service.AuthContext = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Create a real hosted Stripe Checkout session when STRIPE_API_KEY is configured."""
    if not user.org_id:
        raise HTTPException(status_code=400, detail="User is not attached to an organization")
    await quota_service.ensure_default_plans(db)
    plan = await db.get(PlanTier, request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan tier not found")

    base_public = (settings.PUBLIC_API_URL or "").rstrip("/")
    success_url = _validate_checkout_redirect_url(request.success_url, f"{base_public}/?checkout=success", "success_url")
    cancel_url = _validate_checkout_redirect_url(request.cancel_url, f"{base_public}/?checkout=cancel", "cancel_url")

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
                    "success_url": success_url,
                    "cancel_url": cancel_url,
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
    user: auth_service.AuthContext = Depends(auth_service.require_role(["admin"])),
    db: AsyncSession = Depends(get_db),
):
    """Switch org plan directly in development/test mode; disabled in production without signed webhook."""
    if settings.is_production:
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
    quota_service.invalidate_plan_cache(org_id=user.org_id)

    return {"org_id": user.org_id, "plan_id": plan.id, "plan_name": plan.name, "status": "active"}


def _resolve_subscription_outcome(request: BillingWebhookRequest) -> tuple[str, str, bool]:
    """Return (sub_status, target_plan_id, activated) from verified payment/subscription state."""
    ev = (request.event_type or "").strip()
    pay_status = (request.payment_status or "").strip().lower()
    sub_state = (request.subscription_status or "").strip().lower()

    if ev in ("customer.subscription.deleted", "subscription.canceled", "subscription_cancelled", "subscription_expired"):
        return "canceled", "free", False
    if ev in ("customer.subscription.paused", "subscription_paused"):
        return "paused", "free", False
    if ev in ("invoice.payment_failed", "checkout.session.async_payment_failed", "subscription_payment_failed"):
        return "past_due", "free", False

    if ev in ("checkout.session.completed", "checkout.session.async_payment_succeeded", "order_created"):
        if pay_status not in ("paid", "no_payment_required"):
            return "past_due", "free", False
        return "active", request.plan_id, True

    if ev in ("customer.subscription.created", "customer.subscription.updated", "subscription_created", "subscription_updated"):
        if sub_state in ("active", "trialing", "on_trial"):
            return "active", request.plan_id, True
        if sub_state == "paused":
            return "paused", "free", False
        if sub_state == "canceled" or sub_state == "cancelled":
            return "canceled", "free", False
        return (sub_state or "past_due"), "free", False

    return "past_due", "free", False


@router.post("/webhook", response_model=dict)
async def billing_webhook(
    raw_req: Request,
    stripe_signature: str | None = Header(default=None),
    x_signature: str | None = Header(default=None),
    x_event_id: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Strict HMAC-verified Stripe / LemonSqueezy webhook with replay deduplication & status verification."""
    raw_body = await raw_req.body()
    try:
        payload_dict = json.loads(raw_body.decode("utf-8"))
        if not isinstance(payload_dict, dict):
            raise ValueError("Webhook payload must be a JSON object")

        # Native Stripe nested event envelope
        if "type" in payload_dict and isinstance(payload_dict.get("data"), dict) and isinstance(
            payload_dict["data"].get("object"), dict
        ) and "org_id" not in payload_dict:
            obj = payload_dict["data"]["object"]
            meta = obj.get("metadata") or {}
            ev_type = str(payload_dict.get("type") or "")
            raw_status = str(obj.get("status") or "").lower() or None
            pay_status = str(obj.get("payment_status") or "").lower() or None
            normalized = {
                "provider": "stripe",
                "event_id": payload_dict.get("id") or x_event_id,
                "event_type": ev_type,
                "org_id": meta.get("org_id") or obj.get("client_reference_id") or "",
                "plan_id": meta.get("plan_id") or "free",
                "payment_status": pay_status,
                "subscription_status": raw_status,
                "external_customer_id": obj.get("customer"),
                "external_subscription_id": obj.get("subscription") or obj.get("id"),
            }
            request = BillingWebhookRequest(**normalized)
        # Native LemonSqueezy nested envelope
        elif isinstance(payload_dict.get("meta"), dict) and isinstance(payload_dict.get("data"), dict) and "org_id" not in payload_dict:
            meta = payload_dict["meta"]
            custom = meta.get("custom_data") or {}
            attrs = (payload_dict["data"].get("attributes") or {}) if isinstance(payload_dict["data"], dict) else {}
            ev_type = str(meta.get("event_name") or "")
            normalized = {
                "provider": "lemonsqueezy",
                "event_id": meta.get("webhook_id") or payload_dict["data"].get("id") or x_event_id,
                "event_type": ev_type,
                "org_id": custom.get("org_id") or "",
                "plan_id": custom.get("plan_id") or "free",
                "payment_status": str(attrs.get("status") or "").lower() or None,
                "subscription_status": str(attrs.get("status") or "").lower() or None,
                "external_customer_id": str(attrs.get("customer_id") or "") or None,
                "external_subscription_id": str(payload_dict["data"].get("id") or "") or None,
            }
            request = BillingWebhookRequest(**normalized)
        else:
            if not payload_dict.get("event_id") and x_event_id:
                payload_dict["event_id"] = x_event_id
            request = BillingWebhookRequest(**payload_dict)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid webhook JSON payload: {e}")

    # Verify provider-specific signature BEFORE any state mutation (and never mix headers across providers)
    provider_sig = stripe_signature if request.provider == "stripe" else x_signature
    _verify_webhook_hmac(request.provider, raw_body, provider_sig)

    allowed_events = _STRIPE_ALLOWED_EVENTS if request.provider == "stripe" else _LEMON_ALLOWED_EVENTS
    if request.event_type not in allowed_events:
        raise HTTPException(status_code=400, detail=f"Unsupported {request.provider} webhook event '{request.event_type}'")

    resolved_event_id = (request.event_id or "").strip()
    if not resolved_event_id:
        raise HTTPException(status_code=422, detail="Webhook payload must include a non-empty event_id")

    await quota_service.ensure_default_plans(db)
    org = await db.get(Organization, request.org_id)
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")
    plan = await db.get(PlanTier, request.plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan tier not found")

    # Idempotent event deduplication check
    existing_event = (
        await db.execute(
            select(BillingWebhookEvent)
            .where(BillingWebhookEvent.provider == request.provider)
            .where(BillingWebhookEvent.event_id == resolved_event_id)
        )
    ).scalar_one_or_none()
    if existing_event:
        existing_sub = (
            await db.execute(select(OrgSubscription).where(OrgSubscription.org_id == org.id))
        ).scalar_one_or_none()
        return {
            "received": True,
            "duplicate": True,
            "event_id": resolved_event_id,
            "provider": request.provider,
            "org_id": org.id,
            "plan_tier": org.plan_tier,
            "status": existing_sub.status if existing_sub else "active",
        }

    new_status, effective_plan_id, activated = _resolve_subscription_outcome(request)
    effective_plan = await db.get(PlanTier, effective_plan_id) or plan

    try:
        async with db.begin_nested():
            db.add(
                BillingWebhookEvent(
                    id=str(uuid.uuid4()),
                    provider=request.provider,
                    event_id=resolved_event_id,
                    event_type=request.event_type,
                    org_id=org.id,
                    outcome="activated" if activated else new_status,
                    processed_at=utc_now(),
                )
            )
            await db.flush()
    except IntegrityError:
        existing_sub = (
            await db.execute(select(OrgSubscription).where(OrgSubscription.org_id == org.id))
        ).scalar_one_or_none()
        return {
            "received": True,
            "duplicate": True,
            "event_id": resolved_event_id,
            "provider": request.provider,
            "org_id": org.id,
            "plan_tier": org.plan_tier,
            "status": existing_sub.status if existing_sub else "active",
        }

    sub = (
        await db.execute(select(OrgSubscription).where(OrgSubscription.org_id == org.id))
    ).scalar_one_or_none()
    if not sub:
        sub = OrgSubscription(
            id=str(uuid.uuid4()),
            org_id=org.id,
            plan_id=effective_plan.id,
            status=new_status,
            billing_provider=request.provider,
            external_customer_id=request.external_customer_id,
            external_subscription_id=request.external_subscription_id,
        )
        db.add(sub)
    else:
        sub.plan_id = effective_plan.id
        sub.billing_provider = request.provider
        sub.status = new_status
        if request.external_customer_id:
            sub.external_customer_id = request.external_customer_id
        if request.external_subscription_id:
            sub.external_subscription_id = request.external_subscription_id
        sub.updated_at = utc_now()

    org.plan_tier = effective_plan.id
    await db.flush()
    quota_service.invalidate_plan_cache(org_id=org.id)

    return {
        "received": True,
        "duplicate": False,
        "event_id": resolved_event_id,
        "provider": request.provider,
        "org_id": org.id,
        "plan_tier": org.plan_tier,
        "status": sub.status,
    }
