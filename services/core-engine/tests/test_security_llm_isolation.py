import pytest

from helpers import isolated_app_client


@pytest.fixture()
def isolated_env(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    with isolated_app_client(monkeypatch, prefix="autosage_sec06_") as env:
        yield env


def test_llm_analytics_usage_and_evals_isolated_by_organization(isolated_env, monkeypatch):
    """SEC-06: Org A, Org B, and anonymous callers never see another tenant's LLM logs, spend, or evals."""
    client, _, _, _ = isolated_env
    from config import settings

    org_a = client.post(
        "/api/v1/auth/register",
        json={"email": "llm-a@example.com", "password": "Password123!", "org_name": "LLM Org A"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {org_a['access_token']}"}
    pid_a = client.post("/api/v1/projects", headers=hdr_a, json={"name": "LLM Proj A"}).json()["id"]

    org_b = client.post(
        "/api/v1/auth/register",
        json={"email": "llm-b@example.com", "password": "Password123!", "org_name": "LLM Org B"},
    ).json()
    hdr_b = {"Authorization": f"Bearer {org_b['access_token']}"}
    pid_b = client.post("/api/v1/projects", headers=hdr_b, json={"name": "LLM Proj B"}).json()["id"]

    # Seed LLM logs & evals in Org A and Org B
    res_a = client.post(
        "/api/v1/llm/chat/completions",
        headers=hdr_a,
        json={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Secret Org A prompt alpha"}],
            "project_id": pid_a,
            "project_tag": "tag-alpha",
            "simulate_if_unconfigured": True,
        },
    )
    assert res_a.status_code == 200, res_a.text

    res_b = client.post(
        "/api/v1/llm/chat/completions",
        headers=hdr_b,
        json={
            "provider": "openai",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Secret Org B prompt beta"}],
            "project_id": pid_b,
            "project_tag": "tag-beta",
            "simulate_if_unconfigured": True,
        },
    )
    assert res_b.status_code == 200, res_b.text

    ev_a = client.post(
        "/api/v1/llm/evals/run",
        headers=hdr_a,
        json={
            "name": "OrgA Eval",
            "project_id": pid_a,
            "provider": "openai",
            "model": "gpt-4o-mini",
            "cases": [{"prompt": "Q_A", "expected_output": "A", "actual_output": "A"}],
        },
    )
    assert ev_a.status_code == 200, ev_a.text

    ev_b = client.post(
        "/api/v1/llm/evals/run",
        headers=hdr_b,
        json={
            "name": "OrgB Eval",
            "project_id": pid_b,
            "provider": "openai",
            "model": "gpt-4o",
            "cases": [{"prompt": "Q_B", "expected_output": "B", "actual_output": "B"}],
        },
    )
    assert ev_b.status_code == 200, ev_b.text

    # 1. Anonymous caller in dev mode (REQUIRE_AUTH=False): must receive ZERO org logs, ZERO spend, ZERO evals
    anon_ana = client.get("/api/v1/llm/analytics")
    assert anon_ana.status_code == 200
    assert anon_ana.json()["summary"]["total_requests"] == 0
    assert anon_ana.json()["summary"]["month_spend_usd"] == 0.0
    assert anon_ana.json()["recent_logs"] == []

    anon_usage = client.get("/api/v1/llm/usage")
    assert anon_usage.status_code == 200
    assert anon_usage.json()["summary"]["total_requests"] == 0
    assert anon_usage.json()["by_tag"] == []

    anon_evals = client.get("/api/v1/llm/evals")
    assert anon_evals.status_code == 200
    assert anon_evals.json() == []

    # Anonymous querying Org A's project_id MUST fail with 401
    assert client.get(f"/api/v1/llm/analytics?project_id={pid_a}").status_code == 401
    assert client.get(f"/api/v1/llm/evals?project_id={pid_a}").status_code == 401

    # 2. Org A sees ONLY Org A data (chat completion + metered eval request)
    ana_a = client.get("/api/v1/llm/analytics", headers=hdr_a).json()
    assert ana_a["summary"]["total_requests"] == 2
    assert set(l["project_tag"] for l in ana_a["recent_logs"]) == {"tag-alpha", "llm-eval"}
    assert "Secret Org B" not in str(ana_a)

    usage_a = client.get("/api/v1/llm/usage", headers=hdr_a).json()
    assert set(t["project_tag"] for t in usage_a["by_tag"]) == {"tag-alpha", "llm-eval"}

    evals_a = client.get("/api/v1/llm/evals", headers=hdr_a).json()
    assert [e["name"] for e in evals_a] == ["OrgA Eval"]

    # 3. Org B sees ONLY Org B data and cannot pass Org A's project_id
    ana_b = client.get("/api/v1/llm/analytics", headers=hdr_b).json()
    assert ana_b["summary"]["total_requests"] == 2
    assert set(l["project_tag"] for l in ana_b["recent_logs"]) == {"tag-beta", "llm-eval"}
    assert "Secret Org A" not in str(ana_b)

    evals_b = client.get("/api/v1/llm/evals", headers=hdr_b).json()
    assert [e["name"] for e in evals_b] == ["OrgB Eval"]

    assert client.get(f"/api/v1/llm/analytics?project_id={pid_a}", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/llm/evals?project_id={pid_a}", headers=hdr_b).status_code == 403

    # 4. In production / REQUIRE_AUTH=True, anonymous callers get 401
    monkeypatch.setattr(settings, "ENV", "production")
    assert client.get("/api/v1/llm/analytics").status_code == 401
    assert client.get("/api/v1/llm/usage").status_code == 401
    assert client.get("/api/v1/llm/evals").status_code == 401
