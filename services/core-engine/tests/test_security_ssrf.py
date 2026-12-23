import http.server
import socket
import threading
import httpx
import pytest

from config import settings
from helpers import isolated_app_client
from services import alert_service, connector_service, federation_service, llm_gateway_service, network_security


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_sec07_") as env:
        yield env


def test_network_policy_blocks_all_ssrf_ip_and_hostname_edge_cases():
    """SEC-07: Block localhost, private IPv4/IPv6, metadata, mapped/NAT64/6to4, and numeric IPv4 encodings."""
    evil_urls = [
        "http://127.0.0.1:8000/secret",
        "http://localhost:3000/hook",
        "http://[::1]:8000/",
        "http://[::ffff:127.0.0.1]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[2002:7f00:0001::]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://127.1/",
        "http://169.254.169.254/latest/meta-data/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.5:8080/",
        "http://172.16.0.10/",
        "http://192.168.1.1/",
        "http://100.64.0.1/",
        "http://0.0.0.0:8000/",
        "http://internal-db.local/",
        "http://redis.internal:6379/",
        "file:///etc/passwd",
        "ftp://example.com/file.csv",
        "https://user:pass@example.com/csv",
    ]
    for url in evil_urls:
        with pytest.raises(ValueError):
            network_security.validate_outbound_url(url, resolve_dns=False)
        with pytest.raises(ValueError):
            alert_service.validate_webhook_url(url)

    # DNS failure fails closed
    with pytest.raises(ValueError, match="DNS resolution failed"):
        network_security.validate_outbound_url("https://nonexistent.invalid.example-domain-xyz/", resolve_dns=True)


def test_dns_rebinding_pinned_ip_and_redirect_blocking(monkeypatch):
    """SEC-07: SafeSyncBackend pins resolved public IP and rejects rebinding to loopback/private IP."""
    calls = {"dns": 0, "dialed_hosts": []}

    # Simulate DNS rebinding & IP pinning in an isolated monkeypatch context
    with monkeypatch.context() as mp:
        def _rebinding_getaddrinfo(host, port, *args, **kwargs):
            calls["dns"] += 1
            ip = "93.184.216.34" if calls["dns"] == 1 else "127.0.0.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 80))]

        mp.setattr(socket, "getaddrinfo", _rebinding_getaddrinfo)

        # 1st validation passes with public IP
        network_security.validate_outbound_url("http://rebind.example.com/data.csv", resolve_dns=True)

        # Actual TCP dial sees rebound 127.0.0.1 and aborts before dialing!
        backend = network_security.SafeSyncBackend(allow_private=False)
        with pytest.raises(ValueError, match="disallowed"):
            backend.connect_tcp("rebind.example.com", 80)

        # Verify pinning: when DNS stays public, super().connect_tcp receives the pinned IP, not hostname
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 80))],
        )
        mp.setattr(
            network_security.SyncBackend,
            "connect_tcp",
            lambda self, host, port, **kw: calls["dialed_hosts"].append((host, port)) or "fake-stream",
        )
        res = backend.connect_tcp("public.example.com", 443)
        assert res == "fake-stream"
        assert calls["dialed_hosts"] == [("93.184.216.34", 443)]

    # Redirect blocking + bounded streaming download via real local test server (using allow_private=True for test server)
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
            elif self.path == "/large":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"a" * 2048)
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"col1,col2\n1,2\n")

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with network_security.create_safe_sync_client(timeout=5.0, allow_private=True) as hc:
            with pytest.raises(ValueError, match="redirects are blocked"):
                network_security.fetch_bounded_bytes(hc, f"http://127.0.0.1:{port}/redirect")
            with pytest.raises(ValueError, match="exceeds maximum allowed size"):
                network_security.fetch_bounded_bytes(hc, f"http://127.0.0.1:{port}/large", max_bytes=512)
            ok = network_security.fetch_bounded_bytes(hc, f"http://127.0.0.1:{port}/ok", max_bytes=512)
            assert ok == b"col1,col2\n1,2\n"
    finally:
        srv.shutdown()
        srv.server_close()


def test_connectors_federation_and_llm_gateway_enforce_ssrf_and_gemini_header(isolated_env, monkeypatch):
    """SEC-07: Connectors, federation, LLM keys/gateway block SSRF, allow dev Ollama only, and use x-goog-api-key."""
    client, _, _, _ = isolated_env

    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "ssrf@example.com", "password": "Password123!", "org_name": "SSRF Org"},
    ).json()
    hdr = {"Authorization": f"Bearer {reg['access_token']}"}
    pid = client.post("/api/v1/projects", headers=hdr, json={"name": "SSRF Proj"}).json()["id"]

    # 1. http_csv, s3_parquet, postgres connectors targeting internal/metadata hosts rejected (even with test_before_save=False)
    for ctype, cfg in (
        ("http_csv", {"url": "http://169.254.169.254/latest/meta-data/"}),
        ("http_csv", {"url": "http://127.0.0.1:8000/health"}),
        ("s3_parquet", {"uri": "s3://b/k.parquet", "endpoint_url": "http://127.0.0.1:9000"}),
        ("postgres", {"host": "127.0.0.1", "port": 5432, "database": "autosage"}),
        ("mysql", {"host": "10.0.0.5", "port": 3306, "database": "erp"}),
    ):
        r = client.post(
            f"/api/v1/projects/{pid}/connectors",
            headers=hdr,
            json={"name": f"evil-{ctype}", "connector_type": ctype, "config": cfg, "test_before_save": False},
        )
        assert r.status_code == 400, f"{ctype} {cfg} should fail with 400, got {r.status_code}: {r.text}"

    # MongoDB internal target rejected by _connect_mongo
    with pytest.raises(ValueError):
        connector_service._connect_mongo({"host": "127.0.0.1", "port": 27017, "database": "admin"})

    # Federation rejects internal postgres/s3 targets at attach/bind time
    import duckdb
    with duckdb.connect() as con:
        with pytest.raises(ValueError):
            federation_service._bind_connection_node(
                con,
                0,
                {"connector_type": "postgres", "table_name": "users", "config": {"host": "127.0.0.1", "port": 5432, "database": "autosage"}},
                100,
            )
        with pytest.raises(ValueError):
            federation_service._bind_connection_node(
                con,
                1,
                {"connector_type": "s3_parquet", "config": {"uri": "s3://b/k.parquet", "endpoint_url": "http://169.254.169.254"}},
                100,
            )

    # 2. LLM provider base_url SSRF & cleartext HTTP rejected; dev Ollama allowed only in non-prod
    for bad_llm_url in (
        "http://169.254.169.254/v1",
        "http://127.0.0.1:8000/v1",
        "http://api.openai.com/v1",  # cleartext HTTP disallowed for OpenAI
    ):
        r = client.post(
            "/api/v1/llm/keys",
            headers=hdr,
            json={"provider": "openai", "api_key": "sk-test", "base_url": bad_llm_url},
        )
        assert r.status_code == 400, f"{bad_llm_url} should be rejected"

    # Dev Ollama allowed when ENV=development and ALLOW_LOCAL_OLLAMA=True, blocked in production
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "ALLOW_LOCAL_OLLAMA", True)
    r_ollama_dev = client.post(
        "/api/v1/llm/keys",
        headers=hdr,
        json={"provider": "ollama", "api_key": "", "base_url": "http://localhost:11434/v1"},
    )
    assert r_ollama_dev.status_code == 200, r_ollama_dev.text

    monkeypatch.setattr(settings, "ENV", "production")
    r_ollama_prod = client.post(
        "/api/v1/llm/keys",
        headers=hdr,
        json={"provider": "ollama", "api_key": "", "base_url": "http://localhost:11434/v1"},
    )
    assert r_ollama_prod.status_code == 400
    monkeypatch.setattr(settings, "ENV", "development")

    # 3. Gemini sends key in x-goog-api-key header, NEVER in URL query string
    captured = {}

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2},
            }

    class _FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers or {}
            return _FakeResp()

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("142.250.80.10", port or 443))],
    )
    monkeypatch.setattr(network_security, "create_safe_async_client", lambda **kw: _FakeAsyncClient())

    import asyncio

    asyncio.run(
        llm_gateway_service.invoke_llm_provider(
            "gemini",
            "gemini-2.0-flash",
            [{"role": "user", "content": "hello"}],
            api_key="AIza_SUPER_SECRET_KEY",
        )
    )
    assert "AIza_SUPER_SECRET_KEY" not in captured["url"]
    assert "key=" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "AIza_SUPER_SECRET_KEY"

    # Explicit ALLOW_PRIVATE_NETWORK_EGRESS=True permits dev local target
    monkeypatch.setattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", True)
    assert network_security.validate_outbound_url("http://127.0.0.1:9000", allow_private=True) == "http://127.0.0.1:9000"
