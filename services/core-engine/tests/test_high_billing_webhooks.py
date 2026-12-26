import hashlib
import hmac
import json
import time
import pytest

from config import settings
from helpers import isolated_app_client


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_auth04_") as env:
        yield env


def _sign_stripe(secret: str, payload: bytes, ts: int) -> str:
    sig = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + payload, hashlib.sha256).hexdigest()
    return f"t={ts},v1={sig}"


def _sign_lemon(secret: str, payload: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def test_webhook_signatures_replay_status_and_checkout_redirects(isolated_env, monkeypatch):
    """AUTH-04: Strict Stripe/LemonSqueezy signature verification, timestamp window, dedup, status checks, redirect allowlist."""
    client, _, _, _ = isolated_env

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "billing@org.io", "password": "Password123!", "org_name": "Billing Org"},
    ).json()
    org_id = reg["org_id"]
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}

    stripe_secret = "whsec_high_auth04_stripe"
    lemon_secret = "lemon_high_auth04_secret"
    monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", stripe_secret)
    monkeypatch.setattr(settings, "LEMONSQUEEZY_WEBHOOK_SECRET", lemon_secret)

    # 1. Expired Stripe signature (>5 minutes old) MUST be rejected with 401
    stale_ts = int(time.time()) - 400
    body_activate = json.dumps({
        "id": "evt_paid_1",
        "type": "checkout.session.completed",
        "data": {
            "object": {
                "id": "cs_1",
                "payment_status": "paid",
                "client_reference_id": org_id,
                "customer": "cus_1",
                "subscription": "sub_1",
                "metadata": {"org_id": org_id, "plan_id": "pro"},
            }
        },
    }).encode("utf-8")
    assert client.post(
        "/api/v1/billing/webhook",
        content=body_activate,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_activate, stale_ts)},
    ).status_code == 401

    # 2. Malformed Stripe header (raw HMAC without t=,v1= AND mixed provider header X-Signature) MUST NOT fall back
    raw_hmac = hmac.new(stripe_secret.encode("utf-8"), body_activate, hashlib.sha256).hexdigest()
    assert client.post(
        "/api/v1/billing/webhook",
        content=body_activate,
        headers={"Content-Type": "application/json", "Stripe-Signature": raw_hmac},
    ).status_code == 401
    assert client.post(
        "/api/v1/billing/webhook",
        content=body_activate,
        headers={"Content-Type": "application/json", "X-Signature": raw_hmac},
    ).status_code == 401

    # 3. Failed payment / paused subscription MUST NOT activate paid plan
    now_ts = int(time.time())
    body_unpaid = json.dumps({
        "id": "evt_unpaid_1",
        "type": "checkout.session.completed",
        "data": {
            "object": {
                "id": "cs_unpaid",
                "payment_status": "unpaid",
                "metadata": {"org_id": org_id, "plan_id": "pro"},
            }
        },
    }).encode("utf-8")
    res_unpaid = client.post(
        "/api/v1/billing/webhook",
        content=body_unpaid,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_unpaid, now_ts)},
    )
    assert res_unpaid.status_code == 200, res_unpaid.text
    assert res_unpaid.json()["plan_tier"] == "free"
    assert res_unpaid.json()["status"] == "past_due"

    body_paused = json.dumps({
        "id": "evt_paused_1",
        "type": "customer.subscription.updated",
        "data": {
            "object": {
                "id": "sub_1",
                "status": "paused",
                "metadata": {"org_id": org_id, "plan_id": "pro"},
            }
        },
    }).encode("utf-8")
    res_paused = client.post(
        "/api/v1/billing/webhook",
        content=body_paused,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_paused, now_ts)},
    )
    assert res_paused.status_code == 200
    assert res_paused.json()["plan_tier"] == "free"
    assert res_paused.json()["status"] == "paused"

    # 4. Unsupported event type rejected cleanly
    body_unknown = json.dumps({
        "id": "evt_unknown_1",
        "type": "invoice.upcoming",
        "data": {"object": {"metadata": {"org_id": org_id, "plan_id": "enterprise"}}},
    }).encode("utf-8")
    assert client.post(
        "/api/v1/billing/webhook",
        content=body_unknown,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_unknown, now_ts)},
    ).status_code == 400

    # 5. Valid paid event activates Pro ONCE; replay with same event_id is deduplicated & does not mutate later downgrade
    res_ok = client.post(
        "/api/v1/billing/webhook",
        content=body_activate,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_activate, now_ts)},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["plan_tier"] == "pro"
    assert res_ok.json()["duplicate"] is False

    # Downgrade via cancellation
    body_cancel = json.dumps({
        "id": "evt_cancel_1",
        "type": "customer.subscription.deleted",
        "data": {"object": {"id": "sub_1", "status": "canceled", "metadata": {"org_id": org_id, "plan_id": "pro"}}},
    }).encode("utf-8")
    res_cancel = client.post(
        "/api/v1/billing/webhook",
        content=body_cancel,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_cancel, now_ts)},
    )
    assert res_cancel.status_code == 200
    assert res_cancel.json()["plan_tier"] == "free"
    assert res_cancel.json()["status"] == "canceled"

    # Replay evt_paid_1 MUST return duplicate=True and MUST NOT re-activate canceled Pro subscription
    res_replay = client.post(
        "/api/v1/billing/webhook",
        content=body_activate,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, body_activate, now_ts)},
    )
    assert res_replay.status_code == 200
    assert res_replay.json()["duplicate"] is True
    assert res_replay.json()["plan_tier"] == "free"
    assert res_replay.json()["status"] == "canceled"

    # 6. LemonSqueezy uses X-Signature only (never Stripe-Signature)
    lemon_body = json.dumps({
        "provider": "lemonsqueezy",
        "event_id": "ls_evt_1",
        "event_type": "subscription_updated",
        "subscription_status": "active",
        "org_id": org_id,
        "plan_id": "enterprise",
    }).encode("utf-8")
    assert client.post(
        "/api/v1/billing/webhook",
        content=lemon_body,
        headers={"Content-Type": "application/json", "Stripe-Signature": _sign_stripe(stripe_secret, lemon_body, now_ts)},
    ).status_code == 401
    ls_ok = client.post(
        "/api/v1/billing/webhook",
        content=lemon_body,
        headers={"Content-Type": "application/json", "X-Signature": _sign_lemon(lemon_secret, lemon_body)},
    )
    assert ls_ok.status_code == 200
    assert ls_ok.json()["plan_tier"] == "enterprise"

    # 7. Untrusted checkout success/cancel URLs rejected (400)
    monkeypatch.setattr(settings, "STRIPE_API_KEY", "sk_test_dummy")
    bad_redirect = client.post(
        "/api/v1/billing/checkout",
        headers=hdr,
        json={"plan_id": "pro", "provider": "stripe", "success_url": "https://evil-phish.example/steal"},
    )
    assert bad_redirect.status_code == 400
    bad_cancel = client.post(
        "/api/v1/billing/checkout",
        headers=hdr,
        json={"plan_id": "pro", "provider": "stripe", "cancel_url": "javascript:alert(1)"},
    )
    assert bad_cancel.status_code == 400

