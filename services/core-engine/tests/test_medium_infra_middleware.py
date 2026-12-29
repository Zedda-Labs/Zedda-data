import pytest
from cryptography.fernet import Fernet
from starlette.requests import Request

from config import settings
from helpers import isolated_app_client
from services import rate_limit_service


@pytest.fixture()
def isolated_env(monkeypatch):
    rate_limit_service.reset_rate_limit_state()
    with isolated_app_client(monkeypatch, prefix="autosage_infra07_") as env:
        yield env
    rate_limit_service.reset_rate_limit_state()


def _make_request(peer_ip: str, headers: dict[str, str], scheme: str = "http") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/health",
        "scheme": scheme,
        "client": (peer_ip, 51234),
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()],
    }
    return Request(scope)


def test_infra07_security_headers_docs_toggle_and_case_insensitive_env(isolated_env, monkeypatch):
    """INFRA-07: Enforce security headers, production docs hiding (even with 'Production' casing), and HSTS only on HTTPS."""
    client, _, _, _ = isolated_env

    # 1. Development exposes /docs & omits HSTS on plain HTTP
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "ENABLE_API_DOCS", None)
    dev_health = client.get("/health")
    assert dev_health.status_code == 200
    assert dev_health.headers["x-content-type-options"] == "nosniff"
    assert dev_health.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert dev_health.headers["x-frame-options"] == "DENY"
    assert "content-security-policy" in dev_health.headers
    assert "strict-transport-security" not in dev_health.headers
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200

    # 2. Mixed-case 'Production' normalizes cleanly and disables /docs, /redoc, /openapi.json
    monkeypatch.setattr(settings, "ENV", "Production")
    assert settings.is_production is True
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert "docs" not in client.get("/").json()

    # 3. Explicit opt-in allows docs if deliberately configured
    monkeypatch.setattr(settings, "ENABLE_API_DOCS", True)
    assert client.get("/docs").status_code == 200
    monkeypatch.setattr(settings, "ENABLE_API_DOCS", None)

    # 4. HSTS emitted in production ONLY when request arrives over trusted HTTPS
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.0.0.0/8")
    https_res = client.get("https://testserver/health")
    assert https_res.status_code == 200
    assert "max-age=31536000" in https_res.headers.get("strict-transport-security", "")


def test_infra07_trusted_proxy_ip_extraction_and_rate_limiting(isolated_env, monkeypatch):
    """INFRA-07: Prevent X-Forwarded-For spoofing, enforce 429 limits, and fail closed on Redis outage in prod."""
    client, _, _, _ = isolated_env

    # Untrusted peer cannot spoof X-Forwarded-For
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", "10.10.0.0/16")
    untrusted_req = _make_request("203.0.113.5", {"X-Forwarded-For": "1.2.3.4"})
    assert rate_limit_service.extract_client_ip(untrusted_req) == "203.0.113.5"

    # Trusted proxy walks right-to-left skipping proxy hops
    trusted_req = _make_request("10.10.1.9", {"X-Forwarded-For": "198.51.100.77, 10.10.1.2"})
    assert rate_limit_service.extract_client_ip(trusted_req) == "198.51.100.77"

    # Auth rate limit boundary returns consistent 429 + Retry-After
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTH_PER_MINUTE", 3)
    for _ in range(3):
        r = client.post("/api/v1/auth/login", json={"email": "nobody@x.io", "password": "wrong"})
        assert r.status_code == 401
    limited = client.post("/api/v1/auth/login", json={"email": "nobody@x.io", "password": "wrong"})
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1

    # Production + WORKER_MODE=redis with broken Redis fails closed (503) instead of failing open!
    rate_limit_service.reset_rate_limit_state()
    monkeypatch.setattr(settings, "ENV", "Production")
    monkeypatch.setattr(settings, "SECRET_KEY", "prod-jwt-secret-key-that-is-very-long-and-random-123456")
    monkeypatch.setattr(settings, "ENCRYPTION_KEY", Fernet.generate_key().decode("ascii"))
    monkeypatch.setattr(settings, "ARTIFACT_SIGNING_KEY", "prod-artifact-signing-key-distinct-and-random-789012")
    monkeypatch.setattr(settings, "WORKER_MODE", "redis")
    monkeypatch.setattr(settings, "RATE_LIMIT_FAIL_CLOSED_IN_PROD", True)

    class _BrokenRedis:
        async def eval(self, *a, **kw):
            raise ConnectionError("redis down")

    monkeypatch.setattr(rate_limit_service, "_get_async_redis_client", lambda: _BrokenRedis())
    outage_res = client.post("/api/v1/auth/login", json={"email": "a@b.com", "password": "pw"})
    assert outage_res.status_code == 503
    # /health remains exempt for load balancers
    assert client.get("/health").status_code == 200
