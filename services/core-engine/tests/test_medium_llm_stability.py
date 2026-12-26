import asyncio
import json
import httpx
import pytest

from config import settings
from helpers import isolated_app_client
from models.orm_models import AlertChannel, LLMEvalRun, LLMRequestLog, OrgLLMBudget
from services import alert_service, llm_gateway_service, network_security


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_be05_") as env:
        yield env


def test_be05_malformed_jsonl_empty_choices_and_secret_protection(isolated_env, monkeypatch):
    """BE-05: Line-level JSONL validation (422, no partial DB writes) + empty/malformed provider choices (502, no IndexError/key leak)."""
    client, _, session_factory, _ = isolated_env

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "be05_eval@org.io", "password": "Password123!", "org_name": "BE05 Org"},
    ).json()
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    pid = client.post("/api/v1/projects", headers=hdr, json={"name": "BE05 Eval Proj"}).json()["id"]

    # 1. Malformed JSONL on line 2 rejects cleanly with 422 & creates ZERO partial LLMEvalRun rows
    bad_jsonl = (
        '{"prompt": "Q1", "expected_output": "A1", "actual_output": "A1"}\n'
        '{"prompt": "Q2", broken_json\n'
        '{"prompt": "Q3", "expected_output": "A3"}\n'
    ).encode("utf-8")
    r_bad = client.post(
        "/api/v1/llm/evals/upload",
        headers=hdr,
        data={"name": "Bad JSONL", "project_id": pid},
        files={"file": ("bad.jsonl", bad_jsonl, "application/jsonl")},
    )
    assert r_bad.status_code == 422
    assert "line 2" in r_bad.json()["detail"].lower()

    # Schema validation on line 2 (missing expected_output) -> 422
    missing_field_jsonl = (
        '{"prompt": "Q1", "expected_output": "A1", "actual_output": "A1"}\n'
        '{"prompt": "Q2"}\n'
    ).encode("utf-8")
    r_bad2 = client.post(
        "/api/v1/llm/evals/upload",
        headers=hdr,
        data={"name": "Missing Fields", "project_id": pid},
        files={"file": ("bad2.jsonl", missing_field_jsonl, "application/jsonl")},
    )
    assert r_bad2.status_code == 422

    async def _count_evals():
        from sqlalchemy import func, select
        async with session_factory() as db:
            return (await db.execute(select(func.count(LLMEvalRun.id)))).scalar() or 0

    assert asyncio.run(_count_evals()) == 0

    # 2. Upstream provider returning empty choices / invalid shapes raises 502 (no IndexError, no key leak)
    secret_key = "sk-be05-upstream-secret-canary-999"
    monkeypatch.setattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", True)
    monkeypatch.setattr(llm_gateway_service, "validate_provider_base_url", lambda prov, url: url)
    key_res = client.post(
        "/api/v1/llm/keys",
        headers=hdr,
        json={"provider": "openai", "api_key": secret_key, "base_url": "https://mock-llm.example.com/v1"},
    )
    assert key_res.status_code == 200, key_res.text

    for bad_body in (
        {"id": "1", "choices": []},
        {"id": "2", "choices": [{"index": 0, "message": {}}]},
        {"id": "3"},
    ):
        class _FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, *args, **kwargs):
                return httpx.Response(200, json=bad_body, request=httpx.Request("POST", "https://mock-llm.example.com/v1/chat/completions"))

        monkeypatch.setattr(network_security, "create_safe_async_client", lambda **kw: _FakeClient())
        res = client.post(
            "/api/v1/llm/chat/completions",
            headers=hdr,
            json={"provider": "openai", "model": "gpt-4o-mini", "project_id": pid, "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert res.status_code == 502
        assert secret_key not in res.text


def test_be05_persistent_budget_alert_cooldown_and_concurrency(isolated_env, monkeypatch):
    """BE-05: Budget-cap alerts deduplicate across repeated/concurrent requests & persist cooldown across restarts."""
    client, _, session_factory, _ = isolated_env
    monkeypatch.setattr(settings, "LLM_BUDGET_ALERT_COOLDOWN_SECONDS", 3600)

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "be05_alert@org.io", "password": "Password123!", "org_name": "BE05 Alert Org"},
    ).json()
    org_id = reg["org_id"]
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    pid = client.post("/api/v1/projects", headers=hdr, json={"name": "BE05 Alert Proj"}).json()["id"]

    # Configure hard cap of $0.005 and seed spend >= cap
    client.put(
        "/api/v1/llm/budget",
        headers=hdr,
        json={"monthly_budget_usd": 0.005, "alert_threshold_pct": 80.0, "hard_cap_enabled": True},
    )

    async def _seed_over_budget():
        async with session_factory() as db:
            db.add(
                LLMRequestLog(
                    org_id=org_id,
                    project_id=pid,
                    provider="openai",
                    model="gpt-4o-mini",
                    estimated_cost_usd=0.02,
                    status="success",
                )
            )
            await db.commit()

    asyncio.run(_seed_over_budget())

    sent_alerts = []

    async def _spy_dispatch(db, *, event, title, message, org_id=None, project_id=None, metadata=None, http_client=None):
        sent_alerts.append((event, org_id, title))
        return [{"channel_id": "ch-1", "sent": True}]

    monkeypatch.setattr(alert_service, "dispatch_alerts", _spy_dispatch)

    # Fire 5 sequential requests hitting the budget cap -> only ONE alert dispatches!
    for _ in range(5):
        r = client.post(
            "/api/v1/llm/chat/completions",
            headers=hdr,
            json={"provider": "openai", "model": "gpt-4o-mini", "project_id": pid, "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r.status_code == 402
    assert len(sent_alerts) == 1

    # Simulated restart: even with fresh memory/locks, persistent DB cooldown prevents duplicate alerts!
    from routers import llm_ops
    llm_ops._BUDGET_ALERT_LOCKS.clear()
    r_after_restart = client.post(
        "/api/v1/llm/chat/completions",
        headers=hdr,
        json={"provider": "openai", "model": "gpt-4o-mini", "project_id": pid, "messages": [{"role": "user", "content": "Hi again"}]},
    )
    assert r_after_restart.status_code == 402
    assert len(sent_alerts) == 1

    # Concurrent burst hitting budget cap after cooldown expires -> still fires ONLY ONE alert!
    async def _expire_cooldown():
        from datetime import timedelta
        from sqlalchemy import update
        from models.orm_models import utc_now
        async with session_factory() as db:
            await db.execute(
                update(OrgLLMBudget)
                .where(OrgLLMBudget.org_id == org_id)
                .values(last_budget_alert_at=utc_now() - timedelta(hours=2))
            )
            await db.commit()

    asyncio.run(_expire_cooldown())

    async def _concurrent_burst():
        import main as main_mod
        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            return await asyncio.gather(*[
                ac.post(
                    "/api/v1/llm/chat/completions",
                    headers=hdr,
                    json={"provider": "openai", "model": "gpt-4o-mini", "project_id": pid, "messages": [{"role": "user", "content": "Burst"}]},
                )
                for _ in range(8)
            ])

    resps = asyncio.run(_concurrent_burst())
    assert all(r.status_code == 402 for r in resps)
    assert len(sent_alerts) == 2  # Exactly 1 additional alert after cooldown expiration!
