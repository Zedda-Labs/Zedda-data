import logging
import pytest
from urllib.parse import unquote

from config import settings
from helpers import isolated_app_client
from models.orm_models import DataConnection, Dataset, Deployment, ModelArtifact, Project, TrainingRun
from services import bi_service, connector_service, http_safety


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_be02_06_") as env:
        yield env


def test_be02_content_disposition_safety_across_filenames(isolated_env, monkeypatch):
    """BE-02: Strip CR/LF/quotes/separators, support RFC 5987 UTF-8 filenames, and handle empty names cleanly."""
    client, _, session_factory, _ = isolated_env
    import asyncio, io, polars as pl, storage as s3

    # Unit matrix
    cases = [
        ('evil"\r\nX-Injected: 1', "csv"),
        ("../../etc/passwd\\shadow", "csv"),
        ("résumé_データ", "parquet"),
        ("", "csv"),
        ("   \r\n\t  ", "csv"),
        ("clean_report_2026", "csv"),
    ]
    for raw, ext in cases:
        hdr = http_safety.build_content_disposition(raw, ext=ext, fallback="dataset")
        assert "\r" not in hdr and "\n" not in hdr and "\x00" not in hdr
        assert hdr.startswith('attachment; filename="')
        assert "; filename*=UTF-8''" in hdr

    uni_hdr = http_safety.build_content_disposition("résumé_データ", ext="csv")
    encoded_part = uni_hdr.split("filename*=UTF-8''", 1)[1]
    assert unquote(encoded_part) == "résumé_データ.csv"

    # End-to-end download endpoint header verification
    proj = client.post("/api/v1/projects", json={"name": "Header Safety"}).json()
    pid = proj["id"]
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("train.csv", b"a,b\n1,2\n3,4\n", "text/csv")},
    ).json()
    ds_id = up["id"]

    async def _rename_malicious():
        async with session_factory() as db:
            ds = await db.get(Dataset, ds_id)
            ds.name = 'a"\r\nX-Header-Inject: pwned\\../evil_データ'
            await db.commit()

    asyncio.run(_rename_malicious())

    res = client.get(f"/api/v1/datasets/{ds_id}/download?format=csv")
    assert res.status_code == 200
    cd = res.headers["content-disposition"]
    assert "\r" not in cd and "\n" not in cd
    assert "x-header-inject" not in {k.lower() for k in res.headers.keys()}
    assert cd.startswith('attachment; filename="')
    assert "filename*=UTF-8''" in cd


def test_be06_exception_and_credential_redaction_with_correlation_ids(isolated_env, monkeypatch, caplog):
    """BE-06: Redact DSNs, passwords, secrets from API error payloads and logs while preserving X-Request-ID."""
    client, _, _, _ = isolated_env
    proj = client.post("/api/v1/projects", json={"name": "Redaction Safety"}).json()
    pid = proj["id"]

    secret_pw = "UltraSecretPostgresPass_9988"
    internal_dsn = f"postgresql://svc_admin:{secret_pw}@10.22.33.44:5432/prod_warehouse"

    # 1. Connector test_before_save failure must NOT leak DSN password
    monkeypatch.setattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", True)

    def _boom_pg(*args, **kwargs):
        raise RuntimeError(f"FATAL: password authentication failed for DSN {internal_dsn} path=/var/lib/pgsql")

    import psycopg2
    monkeypatch.setattr(psycopg2, "connect", _boom_pg)

    with caplog.at_level(logging.ERROR, logger="autosage.errors"):
        conn_res = client.post(
            f"/api/v1/projects/{pid}/connectors",
            headers={"X-Request-ID": "req-corr-be06-01"},
            json={
                "name": "Internal Warehouse",
                "connector_type": "postgres",
                "config": {"host": "10.22.33.44", "port": 5432, "database": "prod_warehouse", "user": "svc_admin", "password": secret_pw},
                "test_before_save": True,
            },
        )
    assert conn_res.status_code == 400
    assert conn_res.headers.get("x-request-id") == "req-corr-be06-01"
    assert secret_pw not in conn_res.text
    assert "10.22.33.44" not in conn_res.text

    # 2. Connector preview unexpected failure returns reference ID & scrubs DSN password from logs and HTTP body
    saved = client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={
            "name": "Saved PG",
            "connector_type": "postgres",
            "config": {"host": "10.22.33.44", "port": 5432, "database": "prod_warehouse", "user": "svc_admin", "password": secret_pw},
            "test_before_save": False,
        },
    )
    assert saved.status_code == 200
    cid = saved.json()["connection"]["id"]

    with caplog.at_level(logging.ERROR, logger="autosage.errors"):
        prev = client.post(
            f"/api/v1/connectors/{cid}/preview",
            headers={"X-Request-ID": "req-corr-be06-02"},
            json={"sql_or_table": "SELECT 1", "limit": 5},
        )
    assert prev.status_code == 500
    assert prev.headers.get("x-request-id") == "req-corr-be06-02"
    detail = prev.json()["detail"]
    assert "reference: req-corr-be06-02" in detail
    assert secret_pw not in prev.text
    assert "/var/lib/pgsql" not in prev.text
    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_pw not in logged
    assert "***:***@" in logged

    # 3. BI query internal crash returns correlation ID without raw stack/paths
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("bi.csv", b"region,rev\nus,10\n", "text/csv")},
    ).json()

    def _boom_bi(*a, **kw):
        raise RuntimeError(f"DuckDB IO failure at /srv/secret/data.parquet using {internal_dsn}")

    monkeypatch.setattr(bi_service, "execute_bi_query", _boom_bi)
    bi_err = client.post(
        f"/api/v1/datasets/{up['id']}/bi-query",
        headers={"X-Request-ID": "req-corr-be06-03"},
        json={"group_by": ["region"], "aggregations": [{"column": "rev", "func": "sum", "alias": "t"}], "filters": []},
    )
    assert bi_err.status_code == 500
    assert "reference: req-corr-be06-03" in bi_err.json()["detail"]
    assert "/srv/secret/data.parquet" not in bi_err.text
    assert secret_pw not in bi_err.text
