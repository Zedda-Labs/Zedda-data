"""
AutoSage Core Engine — External Database & Cloud Warehouse Connector Service (Task 3.3)
Supports PostgreSQL, MySQL, SQLite, S3 Parquet, and HTTP CSV/Parquet with Fernet-encrypted configs.
"""

import io
import json
import re
import sqlite3
import time
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import boto3
import httpx
import pandas as pd
import polars as pl

from services import auth_service, data_service

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|EXEC|EXECUTE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def encrypt_connection_config(config: Dict[str, Any]) -> str:
    return auth_service.encrypt_secret(json.dumps(config))


def decrypt_connection_config(encrypted_config: str) -> Dict[str, Any]:
    raw = auth_service.decrypt_secret(encrypted_config)
    return json.loads(raw)


def redact_connection_config(config: Dict[str, Any]) -> Dict[str, Any]:
    redacted = dict(config)
    for k in ("password", "secret_key", "aws_secret_access_key", "token", "api_key"):
        if k in redacted and redacted[k]:
            redacted[k] = "••••••••"
    if "uri" in redacted and isinstance(redacted["uri"], str) and "@" in redacted["uri"]:
        redacted["uri"] = re.sub(r":([^:@/]+)@", ":••••@", redacted["uri"])
    return redacted


def _build_read_query(sql_or_table: str, limit: int | None = None) -> str:
    raw = (sql_or_table or "").strip().rstrip(";")
    if not raw:
        raise ValueError("Table name or SQL SELECT query is required")

    if _SAFE_IDENT_RE.match(raw):
        sql = f'SELECT * FROM "{raw}"'
    else:
        if ";" in raw:
            raise ValueError("Multiple SQL statements are not allowed")
        if _FORBIDDEN_SQL_RE.search(raw):
            raise ValueError("Only read-only SELECT queries are allowed")
        upper = raw.lstrip().upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            raise ValueError("Query must start with SELECT or WITH")
        sql = raw

    if limit is not None and "LIMIT" not in sql.upper():
        sql = f"{sql} LIMIT {int(limit)}"
    return sql


def _sqlite_path_from_config(config: Dict[str, Any]) -> str:
    if config.get("path"):
        return str(config["path"])
    uri = str(config.get("uri") or "")
    if uri.startswith("sqlite:///"):
        return uri[len("sqlite:///"):]
    if uri.startswith("sqlite://"):
        return uri[len("sqlite://"):]
    if uri:
        return uri
    raise ValueError("SQLite connector requires 'path' or 'uri'")


def _connect_sql(connector_type: str, config: Dict[str, Any]):
    if connector_type == "sqlite":
        db_path = _sqlite_path_from_config(config)
        return sqlite3.connect(db_path, timeout=10)

    if connector_type == "postgres":
        import psycopg2

        uri = config.get("uri")
        if uri:
            return psycopg2.connect(uri, connect_timeout=8)
        return psycopg2.connect(
            host=config.get("host", "localhost"),
            port=int(config.get("port", 5432)),
            dbname=config.get("database", "postgres"),
            user=config.get("username", config.get("user", "postgres")),
            password=config.get("password", ""),
            connect_timeout=8,
        )

    if connector_type == "mysql":
        import pymysql

        uri = config.get("uri")
        if uri:
            parsed = urlparse(uri)
            return pymysql.connect(
                host=parsed.hostname or "localhost",
                port=parsed.port or 3306,
                database=(parsed.path or "/").lstrip("/"),
                user=parsed.username or "root",
                password=parsed.password or "",
                connect_timeout=8,
            )
        return pymysql.connect(
            host=config.get("host", "localhost"),
            port=int(config.get("port", 3306)),
            database=config.get("database", ""),
            user=config.get("username", config.get("user", "root")),
            password=config.get("password", ""),
            connect_timeout=8,
        )

    raise ValueError(f"Unsupported SQL connector type: {connector_type}")


def _parse_s3_location(config: Dict[str, Any]) -> Tuple[str, str]:
    uri = str(config.get("uri") or "").strip()
    if uri.startswith("s3://"):
        without = uri[5:]
        parts = without.split("/", 1)
        if len(parts) == 2 and parts[0] and parts[1]:
            return parts[0], parts[1]
    bucket = str(config.get("bucket") or "").strip()
    key = str(config.get("key") or "").strip()
    if not bucket or not key:
        raise ValueError("S3 Parquet connector requires 'uri' (s3://bucket/key) or 'bucket' + 'key'")
    return bucket, key


def _fetch_s3_bytes(config: Dict[str, Any]) -> bytes:
    bucket, key = _parse_s3_location(config)
    kwargs: Dict[str, Any] = {"region_name": config.get("region", "us-east-1")}
    if config.get("endpoint_url"):
        kwargs["endpoint_url"] = config["endpoint_url"]
    if config.get("access_key"):
        kwargs["aws_access_key_id"] = config["access_key"]
    if config.get("secret_key"):
        kwargs["aws_secret_access_key"] = config["secret_key"]
    client = boto3.client("s3", **kwargs)
    obj = client.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()


def test_connection(connector_type: str, config: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        if connector_type in ("sqlite", "postgres", "mysql"):
            conn = _connect_sql(connector_type, config)
            try:
                cur = conn.cursor()
                cur.execute("SELECT 1")
                cur.fetchone()
                cur.close()
            finally:
                conn.close()
        elif connector_type == "s3_parquet":
            bucket, key = _parse_s3_location(config)
            kwargs: Dict[str, Any] = {"region_name": config.get("region", "us-east-1")}
            if config.get("endpoint_url"):
                kwargs["endpoint_url"] = config["endpoint_url"]
            if config.get("access_key"):
                kwargs["aws_access_key_id"] = config["access_key"]
            if config.get("secret_key"):
                kwargs["aws_secret_access_key"] = config["secret_key"]
            client = boto3.client("s3", **kwargs)
            client.head_object(Bucket=bucket, Key=key)
        elif connector_type == "http_csv":
            url = str(config.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                raise ValueError("HTTP CSV connector requires a valid http:// or https:// URL")
            with httpx.Client(timeout=8.0, follow_redirects=True) as client:
                r = client.head(url)
                if r.status_code >= 400:
                    r = client.get(url)
                r.raise_for_status()
        else:
            raise ValueError(f"Unsupported connector type: {connector_type}")

        return {
            "ok": True,
            "message": f"Connected to {connector_type} successfully",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    except Exception as e:
        return {
            "ok": False,
            "message": str(e),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


def list_tables(connector_type: str, config: Dict[str, Any]) -> List[str]:
    if connector_type == "sqlite":
        conn = _connect_sql("sqlite", config)
        try:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name")
            return [r[0] for r in cur.fetchall() if not str(r[0]).startswith("sqlite_")]
        finally:
            conn.close()

    if connector_type == "postgres":
        conn = _connect_sql("postgres", config)
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY table_name"
            )
            return [r[0] for r in cur.fetchall()]
        finally:
            conn.close()

    if connector_type == "mysql":
        conn = _connect_sql("mysql", config)
        try:
            cur = conn.cursor()
            cur.execute("SHOW TABLES")
            return [r[0] for r in cur.fetchall()]
        finally:
            conn.close()

    if connector_type == "s3_parquet":
        _, key = _parse_s3_location(config)
        return [key]

    if connector_type == "http_csv":
        return [str(config.get("url") or "remote.csv")]

    return []


def snapshot_to_polars(
    connector_type: str,
    config: Dict[str, Any],
    sql_or_table: str,
    limit: int | None = None,
) -> pl.DataFrame:
    if connector_type in ("sqlite", "postgres", "mysql"):
        query = _build_read_query(sql_or_table, limit=limit)
        conn = _connect_sql(connector_type, config)
        try:
            pdf = pd.read_sql_query(query, conn)
        finally:
            conn.close()
        return pl.from_pandas(pdf)

    if connector_type == "s3_parquet":
        raw = _fetch_s3_bytes(config)
        df = pl.read_parquet(io.BytesIO(raw))
        return df.head(limit) if limit is not None else df

    if connector_type == "http_csv":
        url = str(config.get("url") or sql_or_table or "").strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("Invalid HTTP URL")
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            r = client.get(url)
            r.raise_for_status()
            raw = r.content
        fname = url.split("?")[0].rsplit("/", 1)[-1] or "remote.csv"
        df = data_service.load_to_polars(raw, fname if "." in fname else "remote.csv")
        return df.head(limit) if limit is not None else df

    raise ValueError(f"Unsupported connector type: {connector_type}")


def preview_query(
    connector_type: str,
    config: Dict[str, Any],
    sql_or_table: str,
    limit: int = 50,
) -> Dict[str, Any]:
    df = snapshot_to_polars(connector_type, config, sql_or_table, limit=min(max(1, limit), 500))
    return data_service.get_preview(df, max_rows=limit)

