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
        "http://[::ffff:10.0.0.5]/",
        "http://[64:ff9b::127.0.0.1]/",
        "http://[64:ff9b::169.254.169.254]/",
        "http://[64:ff9b::10.0.0.1]/",
        "http://[64:ff9b:1::13.227.249.116]/",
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

    # Public IPv4 embedded in DNS64 NAT64 (64:ff9b::/96) or IPv4-mapped IPv6 MUST be allowed
    for ok_url in (
        "https://[64:ff9b::13.227.249.116]/services/T0/B0/ABC",
        "https://[::ffff:13.227.249.116]/services/T0/B0/ABC",
    ):
        assert network_security.validate_outbound_url(ok_url, resolve_dns=False) == ok_url
        assert alert_service.validate_webhook_url(ok_url) == ok_url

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

        # DNS64 dual-record response: validates public NAT64 + native IPv4, prefers native IPv4 for dial
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("64:ff9b::de3:f974", port or 443, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("13.227.249.116", port or 443)),
            ],
        )
        assert network_security.resolve_and_validate_ip("hooks.slack.com", 443) == "13.227.249.116"

        # DNS64-only response (IPv6 NAT64 host with no native IPv4) succeeds when embedded IPv4 is public
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("64:ff9b::de3:f974", port or 443, 0, 0)),
            ],
        )
        assert network_security.resolve_and_validate_ip("hooks.slack.com", 443) == "64:ff9b::de3:f974"

        # Mixed public IPv4 + NAT64 wrapping internal IP MUST still fail
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("13.227.249.116", port or 443)),
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("64:ff9b::127.0.0.1", port or 443, 0, 0)),
            ],
        )
        with pytest.raises(ValueError, match="disallowed"):
            network_security.resolve_and_validate_ip("evil-nat64.example.com", 443)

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


def test_postgres_uri_mongodb_s3_and_duckdb_native_drivers_enforced(monkeypatch):
    """SEC-07 follow-up: Verify Postgres multi-host pinning, Mongo SRV/SDAM controls, S3 allowlist, DuckDB fallback & proxy guard."""
    monkeypatch.setattr(settings, "ENV", "development")
    monkeypatch.setattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False)
    monkeypatch.setattr(settings, "S3_CONNECTOR_ALLOWED_HOSTS", "")
    monkeypatch.setattr(settings, "MONGODB_SRV_ALLOWED_HOSTS", "")

    # 1. Proxy env vars do NOT hijack create_safe_sync_client
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:59999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:59999")
    safe_c = network_security.create_safe_sync_client()
    try:
        assert safe_c.trust_env is False
        assert safe_c._mounts == {}
    finally:
        safe_c.close()

    # 2. Multi-host Postgres URI preserves hostnames for TLS while pinning hostaddr IPs and blocking override params
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("93.184.216.34" if "pg1" in host else "93.184.216.35", port or 5432),
                )
            ],
        )
        kw = connector_service._prepare_postgres_connect_kwargs(
            {"uri": "postgresql://u:p@pg1.example.com:5432,pg2.example.com:5433/db?sslmode=verify-full"},
            allow_priv=False,
        )
        assert kw["host"] == "pg1.example.com,pg2.example.com"
        assert kw["hostaddr"] == "93.184.216.34,93.184.216.35"
        assert kw["port"] == "5432,5433"
        assert kw["sslmode"] == "verify-full"

        # Dangerous libpq URI query params rejected
        with pytest.raises(ValueError, match="not permitted"):
            connector_service._prepare_postgres_connect_kwargs(
                {"uri": "postgresql://u:p@pg1.example.com:5432/db?hostaddr=127.0.0.1"},
                allow_priv=False,
            )

    # 3. MongoDB URI pinning + directConnection + mongodb+srv blocking & allowlist
    with pytest.raises(ValueError, match="mongodb\\+srv"):
        connector_service._prepare_mongo_connect_spec(
            {"uri": "mongodb+srv://u:p@cluster0.example.com/crm"},
            allow_priv=False,
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.40", port or 27017))],
        )
        safe_uri, db_name, mongo_kw = connector_service._prepare_mongo_connect_spec(
            {"uri": "mongodb://u:p@mongo1.example.com:27017/crm"},
            allow_priv=False,
        )
        assert safe_uri == "mongodb://u:p@93.184.216.40:27017/crm"
        assert db_name == "crm"
        assert mongo_kw["directConnection"] is True

        # Multi-host replica set URI blocked without allowlist
        with pytest.raises(ValueError, match="MONGODB_SRV_ALLOWED_HOSTS"):
            connector_service._prepare_mongo_connect_spec(
                {"uri": "mongodb://u:p@m1.example.com:27017,m2.example.com:27017/crm"},
                allow_priv=False,
            )

    # Allowlisted SRV works when explicitly configured
    monkeypatch.setattr(settings, "MONGODB_SRV_ALLOWED_HOSTS", "cluster0.example.com")
    srv_uri, _, _ = connector_service._prepare_mongo_connect_spec(
        {"uri": "mongodb+srv://u:p@cluster0.example.com/crm"},
        allow_priv=False,
    )
    assert srv_uri == "mongodb+srv://u:p@cluster0.example.com/crm"

    # 4. S3 custom endpoints disabled in production unless allowlisted
    monkeypatch.setattr(settings, "ENV", "production")
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.50", port or 443))],
        )
        with pytest.raises(ValueError, match="S3_CONNECTOR_ALLOWED_HOSTS"):
            connector_service.validate_connector_network_config(
                "s3_parquet",
                {"uri": "s3://bucket/data.parquet", "endpoint_url": "https://s3.untrusted.example.com"},
            )
        monkeypatch.setattr(settings, "S3_CONNECTOR_ALLOWED_HOSTS", "s3.trusted.example.com")
        connector_service.validate_connector_network_config(
            "s3_parquet",
            {"uri": "s3://bucket/data.parquet", "endpoint_url": "https://s3.trusted.example.com"},
        )

    # 5. DuckDB federation forces Arrow/Python fallback in strict mode (never invoking C++ ATTACH / httpfs)
    import duckdb
    import polars as pl

    monkeypatch.setattr(settings, "ENV", "production")
    monkeypatch.setattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False)
    with monkeypatch.context() as mp:
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.60", port or 5432))],
        )
        mp.setattr(
            federation_service,
            "_try_load_duckdb_extension",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("DuckDB native network extension must not load in strict mode")),
        )
        mp.setattr(
            connector_service,
            "snapshot_to_polars",
            lambda *a, **kw: pl.DataFrame({"id": [1], "v": [10]}),
        )
        with duckdb.connect() as con:
            _, _, mode_pg = federation_service._bind_connection_node(
                con,
                0,
                {"connector_type": "postgres", "table_name": "users", "config": {"host": "pg.example.com", "port": 5432}},
                100,
            )
            _, _, mode_s3 = federation_service._bind_connection_node(
                con,
                1,
                {"connector_type": "s3_parquet", "config": {"uri": "s3://b/f.parquet", "endpoint_url": "https://s3.trusted.example.com"}},
                100,
            )
            assert mode_pg == "arrow_fallback"
            assert mode_s3 == "arrow_fallback"

    # 6. Webhook 3xx redirect treated as failure in alert_service
    from models.orm_models import AlertChannel
    import asyncio

    class _Fake302Resp:
        status_code = 302
        text = "Found"

    class _Fake302Client:
        async def post(self, url, json=None, timeout=8.0):
            return _Fake302Resp()

    with monkeypatch.context() as mp:
        mp.setattr(settings, "ENV", "development")
        mp.setattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False)
        mp.setattr(alert_service, "validate_webhook_url", lambda u: u)
        ch = AlertChannel(id="ch-302", channel_type="slack", encrypted_url="", name="r", enabled=True)
        mp.setattr(alert_service.auth_service, "decrypt_secret", lambda _: "https://hooks.example.com/a")
        res = asyncio.run(
            alert_service.send_channel_webhook(ch, event="test", title="t", message="m", http_client=_Fake302Client())
        )
        assert res["sent"] is False
        assert "redirect" in (res["error"] or "").lower()

    # 7. SEC-12 edge cases: octal/hex/integer/v4-mapped IPv4 forms, unresolvable in prod, caller-injected unsafe client, complete token redaction
    for bad_ip_url in (
        "http://0177.0.0.1/hook",
        "http://0177.0000.0000.0001/hook",
        "http://0x7f.0.0.1/hook",
        "http://[::ffff:0x7f000001]/hook",
    ):
        with pytest.raises(ValueError):
            alert_service.validate_webhook_url(bad_ip_url)

    redacted = alert_service.redact_webhook_url("https://hooks.slack.com/services/T111/B222/SUPERSECRETTOKEN9999?foo=bar")
    assert redacted == "https://hooks.slack.com/***"
    assert "9999" not in redacted and "SECRET" not in redacted and "bar" not in redacted

    # Caller-injected insecure AsyncClient with follow_redirects=True or unpinned transport MUST be blocked
    with monkeypatch.context() as mp:
        mp.setattr(settings, "ENV", "production")
        mp.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))],
        )
        ch = AlertChannel(id="ch-unsafe", channel_type="webhook", encrypted_url="", name="u", enabled=True)
        mp.setattr(alert_service.auth_service, "decrypt_secret", lambda _: "https://hooks.example.com/services/T/B/TOK")

        async def _check_unsafe_clients():
            async with httpx.AsyncClient(follow_redirects=True) as redir_client:
                r1 = await alert_service.send_channel_webhook(ch, event="test", title="t", message="m", http_client=redir_client)
                assert r1["sent"] is False
                assert "redirect" in (r1["error"] or "").lower()
            async with httpx.AsyncClient(follow_redirects=False) as unpinned_client:
                r2 = await alert_service.send_channel_webhook(ch, event="test", title="t", message="m", http_client=unpinned_client)
                assert r2["sent"] is False
                assert "SafeAsyncBackend" in (r2["error"] or "")

        asyncio.run(_check_unsafe_clients())
