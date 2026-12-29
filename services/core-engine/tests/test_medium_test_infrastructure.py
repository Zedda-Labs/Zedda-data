import json
import types

import httpx
import pytest
from sqlalchemy import select

from helpers import isolated_app_client
from models.orm_models import LLMRequestLog, Organization, OrgMembership, User


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_test01_") as env:
        yield env


def _register(client, email: str, password: str, name: str) -> str:
    r_reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "name": name},
    )
    assert r_reg.status_code in (200, 201), r_reg.text
    return r_reg.json()["user_id"]


def _login(client, email: str, password: str):
    r_log = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r_log.status_code == 200, r_log.text
    return {"Authorization": f"Bearer {r_log.json()['access_token']}"}


def test_test01_rbac_role_matrix_and_tenant_isolation(isolated_env, monkeypatch):
    """Verify full RBAC role matrix (owner/admin/editor/viewer/outsider/anon) across core endpoints."""
    import asyncio
    from config import settings

    client, _, session_factory, _ = isolated_env
    monkeypatch.setattr(settings, "REQUIRE_AUTH", True)

    pw = "StrongMatrixPass#2026"
    uid_owner = _register(client, "owner@org1.example.com", pw, "Owner")
    uid_admin = _register(client, "admin@org1.example.com", pw, "Admin")
    uid_editor = _register(client, "editor@org1.example.com", pw, "Editor")
    uid_viewer = _register(client, "viewer@org1.example.com", pw, "Viewer")
    _register(client, "outsider@org2.example.com", pw, "Outsider")

    async def _seed_memberships():
        async with session_factory() as db:
            org = (
                await db.execute(
                    select(Organization)
                    .join(OrgMembership, OrgMembership.org_id == Organization.id)
                    .where(OrgMembership.user_id == uid_owner)
                )
            ).scalar_one()
            for uid, role in ((uid_admin, "admin"), (uid_editor, "editor"), (uid_viewer, "viewer")):
                u = await db.get(User, uid)
                assert u is not None
                u.org_id = org.id
                u.role = role
                db.add(OrgMembership(org_id=org.id, user_id=uid, role=role))
            await db.commit()

    asyncio.run(_seed_memberships())

    hdr_owner = _login(client, "owner@org1.example.com", pw)
    hdr_admin = _login(client, "admin@org1.example.com", pw)
    hdr_editor = _login(client, "editor@org1.example.com", pw)
    hdr_viewer = _login(client, "viewer@org1.example.com", pw)
    hdr_outsider = _login(client, "outsider@org2.example.com", pw)

    # Clear cookies on the shared TestClient before making explicit Bearer/anonymous calls
    client.cookies.clear()

    # Anonymous rejected on project creation/list
    assert client.get("/api/v1/projects").status_code == 401
    assert client.post("/api/v1/projects", json={"name": "AnonProj"}).status_code == 401

    # Owner and editor can read/create; viewer cannot create
    assert client.post("/api/v1/projects", json={"name": "ViewerBlocked"}, headers=hdr_viewer).status_code == 403
    r_proj = client.post("/api/v1/projects", json={"name": "MatrixProj"}, headers=hdr_owner)
    assert r_proj.status_code in (200, 201), r_proj.text
    pid = r_proj.json()["id"]

    # Viewer can read project; outsider cannot
    assert client.get(f"/api/v1/projects/{pid}", headers=hdr_viewer).status_code == 200
    assert client.get(f"/api/v1/projects/{pid}", headers=hdr_outsider).status_code in (403, 404)

    # Upload dataset: viewer blocked (403), outsider blocked (403/404), editor succeeds
    csv_payload = b"f1,f2,target\n1.0,2.0,0\n3.0,4.0,1\n"
    assert (
        client.post(
            "/api/v1/datasets/upload",
            data={"project_id": pid},
            files={"file": ("m.csv", csv_payload, "text/csv")},
            headers=hdr_viewer,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/datasets/upload",
            data={"project_id": pid},
            files={"file": ("m.csv", csv_payload, "text/csv")},
            headers=hdr_outsider,
        ).status_code
        in (403, 404)
    )
    r_up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("m.csv", csv_payload, "text/csv")},
        headers=hdr_editor,
    )
    assert r_up.status_code == 200, r_up.text
    ds_id = r_up.json()["id"]
    assert client.get(f"/api/v1/datasets/{ds_id}/profile", headers=hdr_viewer).status_code == 200

    # Delete project: viewer & outsider blocked, admin/owner allowed
    assert client.delete(f"/api/v1/projects/{pid}", headers=hdr_viewer).status_code == 403
    assert client.delete(f"/api/v1/projects/{pid}", headers=hdr_outsider).status_code in (403, 404)
    assert client.delete(f"/api/v1/projects/{pid}", headers=hdr_admin).status_code == 200


def test_test01_mocked_http_llm_gateway_end_to_end(isolated_env, monkeypatch):
    """Exercise /api/v1/llm/chat/completions through real gateway HTTP parsing via httpx.MockTransport."""
    import asyncio
    from routers import llm_ops
    from services import llm_gateway_service

    client, _, session_factory, _ = isolated_env

    captured_requests = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mock-1",
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Model B leads on ROC AUC."}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
            },
        )

    transport = httpx.MockTransport(_handler)
    orig_async_client = httpx.AsyncClient

    def _mock_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(llm_gateway_service.httpx, "AsyncClient", _mock_async_client)

    async def _fake_creds(_db, _org_id, provider):
        if provider == "openai":
            return ("sk-canary-secret-value-do-not-leak", None)
        return (None, None)

    monkeypatch.setattr(llm_ops, "_resolve_provider_credentials", _fake_creds)

    res = client.post(
        "/api/v1/llm/chat/completions",
        json={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Contact bob@company.org — which model won?"}],
            "project_tag": "ci-llm-e2e",
            "redact_pii": True,
            "simulate_if_unconfigured": False,
        },
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["choices"][0]["message"]["content"] == "Model B leads on ROC AUC."
    assert payload["usage"]["total_tokens"] == 37
    assert "sk-canary-secret-value-do-not-leak" not in json.dumps(payload)

    assert len(captured_requests) == 1
    sent = captured_requests[0]
    assert sent["url"] == "https://api.openai.com/v1/chat/completions"
    assert sent["headers"]["authorization"] == "Bearer sk-canary-secret-value-do-not-leak"
    assert "bob@company.org" not in json.dumps(sent["body"])

    async def _check_db():
        async with session_factory() as db:
            logs = (await db.execute(select(LLMRequestLog))).scalars().all()
            assert len(logs) == 1
            assert logs[0].project_tag == "ci-llm-e2e"
            assert logs[0].total_tokens == 37

    asyncio.run(_check_db())


def test_alembic_env_widens_postgres_version_column():
    """Verify alembic/env.py widens alembic_version.version_num on PostgreSQL (>32 char revision IDs)."""
    import ast
    import pathlib

    env_path = pathlib.Path(__file__).resolve().parents[1] / "alembic" / "env.py"
    source = env_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_ensure_wide_version_column"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict = {}
    exec(compile(ast.fix_missing_locations(mod), str(env_path), "exec"), {"Connection": object}, ns)
    ensure_fn = ns["_ensure_wide_version_column"]

    class _FakeDialect:
        def __init__(self, name: str):
            self.name = name

    class _FakeConn:
        def __init__(self, dialect_name: str):
            self.dialect = _FakeDialect(dialect_name)
            self.sqls: list[str] = []

        def exec_driver_sql(self, sql: str):
            self.sqls.append(sql)

    pg_conn = _FakeConn("postgresql")
    ensure_fn(pg_conn)
    assert len(pg_conn.sqls) == 2
    assert "CREATE TABLE IF NOT EXISTS alembic_version" in pg_conn.sqls[0]
    assert "VARCHAR(128)" in pg_conn.sqls[1]

    sqlite_conn = _FakeConn("sqlite")
    ensure_fn(sqlite_conn)
    assert sqlite_conn.sqls == []
