"""
AutoSage Core Engine — External Database & Cloud Warehouse Connector Service (Task 3.3)
Supports PostgreSQL, MySQL, SQLite, S3 Parquet, and HTTP CSV/Parquet with Fernet-encrypted configs.
"""

import datetime as dt
import io
import json
import pathlib
import re
import sqlite3
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import pandas as pd
import polars as pl

from config import settings
from services import auth_service, data_service, network_security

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


def _active_sqlite_db_path() -> Optional[pathlib.Path]:
    """Return resolved filesystem path of AutoSage's active SQLite metadata DB, if any."""
    url = str(getattr(settings, "DATABASE_URL", "") or "").strip()
    if not url.lower().startswith("sqlite"):
        return None
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if url.startswith(prefix):
            raw = url[len(prefix) :].split("?", 1)[0]
            if raw and raw != ":memory:":
                return pathlib.Path(raw).expanduser().resolve()
    return None


def _sqlite_path_from_config(config: Dict[str, Any]) -> str:
    raw = ""
    if config.get("path"):
        raw = str(config["path"]).strip()
    elif config.get("uri"):
        raw = str(config["uri"]).strip()
    if not raw:
        raise ValueError("SQLite connector requires 'path' or 'uri'")
    if "\x00" in raw or "?" in raw or "#" in raw or "%" in raw:
        raise ValueError("SQLite URI query parameters, fragments, and percent-encoded paths are not permitted")
    lower = raw.lower()
    if lower.startswith("file:"):
        raise ValueError("SQLite file: URIs are not permitted")
    if lower.startswith("sqlite:///"):
        raw = raw[len("sqlite:///"):]
    elif lower.startswith("sqlite://"):
        raise ValueError("Unsupported SQLite URI format")
    if not raw:
        raise ValueError("SQLite connector requires a valid path")
    if raw.startswith("\\\\"):
        raise ValueError("UNC SQLite network paths are not permitted")
    return raw


def resolve_safe_sqlite_path(config: Dict[str, Any]) -> str:
    """
    Validate and resolve a SQLite connector target (SEC-08).
    - Allows `:memory:` in-memory databases.
    - Blocks all local filesystem SQLite connectors in production.
    - Blocks internal platform SQLite database access.
    - Confines dev local SQLite paths (after symlink resolution) to SQLITE_CONNECTOR_ALLOWED_DIR (or temp dir).
    """
    raw = _sqlite_path_from_config(config)
    if raw == ":memory:":
        return ":memory:"

    if settings.is_production:
        raise ValueError("Local filesystem SQLite connectors are disabled in production")

    target = pathlib.Path(raw).expanduser().resolve()
    internal = _active_sqlite_db_path()
    if internal is not None and target == internal:
        raise ValueError("Accessing the internal platform SQLite database is not permitted")

    configured_sandbox = str(getattr(settings, "SQLITE_CONNECTOR_ALLOWED_DIR", "") or "").strip()
    if configured_sandbox:
        allowed_roots = [pathlib.Path(configured_sandbox).expanduser().resolve()]
    else:
        allowed_roots = [pathlib.Path(tempfile.gettempdir()).resolve()]

    if not any(target.is_relative_to(root) and target != root for root in allowed_roots):
        raise ValueError("SQLite database path is outside the allowed sandbox directory")

    return str(target)


def _allow_private_egress() -> bool:
    return bool(getattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False))


def validate_connector_network_config(connector_type: str, config: Dict[str, Any]) -> None:
    """Validate connector network targets against SSRF and unsafe local SQLite access before persisting or connecting."""
    allow_priv = _allow_private_egress()
    if connector_type == "sqlite":
        resolve_safe_sqlite_path(config)
    elif connector_type == "http_csv":
        network_security.validate_outbound_url(
            str(config.get("url") or ""),
            allow_private=allow_priv,
            resolve_dns=True,
        )
    elif connector_type == "s3_parquet":
        ep_url = str(config.get("endpoint_url") or "").strip()
        if ep_url:
            network_security.validate_outbound_url(ep_url, allow_private=allow_priv, resolve_dns=True)
    elif connector_type in ("postgres", "mysql"):
        default_port = 5432 if connector_type == "postgres" else 3306
        uri = str(config.get("uri") or "").strip()
        if uri:
            _validate_db_uri_target(uri, default_port)
        else:
            host = str(config.get("host", "localhost"))
            port = int(config.get("port", default_port))
            network_security.validate_outbound_host(host, port=port, allow_private=allow_priv, resolve_dns=True)


def _validate_db_uri_target(uri: str, default_port: int) -> str:
    parsed = urlparse(uri)
    if not parsed.hostname:
        raise ValueError("Database URI must include a valid host")
    port = parsed.port or default_port
    network_security.validate_outbound_host(
        parsed.hostname,
        port=port,
        allow_private=_allow_private_egress(),
        resolve_dns=True,
    )
    return uri


def _connect_sql(connector_type: str, config: Dict[str, Any]):
    allow_priv = _allow_private_egress()
    if connector_type == "sqlite":
        db_path = resolve_safe_sqlite_path(config)
        if db_path == ":memory:":
            return sqlite3.connect(":memory:", timeout=10)
        resolved = pathlib.Path(db_path)
        if not resolved.is_file():
            raise ValueError(f"SQLite file not found: {resolved.name}")
        return sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=10)

    if connector_type == "postgres":
        import psycopg2

        uri = config.get("uri")
        if uri:
            _validate_db_uri_target(str(uri), 5432)
            return psycopg2.connect(uri, connect_timeout=8)
        host = str(config.get("host", "localhost"))
        port = int(config.get("port", 5432))
        pinned_ip = network_security.resolve_and_validate_ip(host, port=port, allow_private=allow_priv)
        return psycopg2.connect(
            host=host,
            hostaddr=pinned_ip,
            port=port,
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
            host = parsed.hostname or ""
            port = parsed.port or 3306
            pinned_ip = network_security.resolve_and_validate_ip(host, port=port, allow_private=allow_priv)
            return pymysql.connect(
                host=pinned_ip,
                port=port,
                database=(parsed.path or "/").lstrip("/"),
                user=parsed.username or "root",
                password=parsed.password or "",
                connect_timeout=8,
            )
        host = str(config.get("host", "localhost"))
        port = int(config.get("port", 3306))
        pinned_ip = network_security.resolve_and_validate_ip(host, port=port, allow_private=allow_priv)
        return pymysql.connect(
            host=pinned_ip,
            port=port,
            database=config.get("database", ""),
            user=config.get("username", config.get("user", "root")),
            password=config.get("password", ""),
            connect_timeout=8,
        )

    raise ValueError(f"Unsupported SQL connector type: {connector_type}")


_FORBIDDEN_MONGO_OPS = {"$where", "$function", "$accumulator"}


def _contains_forbidden_mongo_op(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).strip().lower() in _FORBIDDEN_MONGO_OPS or _contains_forbidden_mongo_op(v):
                return True
    elif isinstance(obj, list):
        return any(_contains_forbidden_mongo_op(item) for item in obj)
    return False


def _sanitize_mongo_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _sanitize_mongo_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_mongo_value(v) for v in val]
    if isinstance(val, dt.datetime):
        return val.isoformat()
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return str(val)


def _connect_mongo(config: Dict[str, Any]):
    from pymongo import MongoClient

    allow_priv = _allow_private_egress()
    uri = str(config.get("uri") or "").strip()
    if uri:
        parsed = urlparse(uri)
        if not parsed.hostname:
            raise ValueError("MongoDB URI must include a valid host")
        network_security.validate_outbound_host(
            parsed.hostname,
            port=parsed.port or 27017,
            allow_private=allow_priv,
            resolve_dns=True,
        )
        db_name = (parsed.path or "").lstrip("/").split("?", 1)[0] or str(config.get("database") or "").strip() or "test"
        client = MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000)
        return client, client[db_name]

    host = str(config.get("host", "localhost"))
    port = int(config.get("port", 27017))
    pinned_ip = network_security.resolve_and_validate_ip(host, port=port, allow_private=allow_priv)
    db_name = str(config.get("database") or "test").strip()
    user = config.get("username", config.get("user"))
    password = config.get("password")
    kwargs: Dict[str, Any] = {
        "host": pinned_ip,
        "port": port,
        "serverSelectionTimeoutMS": 5000,
        "connectTimeoutMS": 5000,
    }
    if user:
        kwargs["username"] = user
        kwargs["password"] = password or ""
    client = MongoClient(**kwargs)
    return client, client[db_name]


def _parse_mongo_query(sql_or_table: str) -> Tuple[str, Dict[str, Any]]:
    raw = (sql_or_table or "").strip()
    if not raw:
        raise ValueError("MongoDB collection name or JSON filter descriptor is required")
    if raw.startswith("{"):
        spec = json.loads(raw)
        if not isinstance(spec, dict) or not spec.get("collection"):
            raise ValueError("MongoDB JSON query must specify 'collection'")
        filt = spec.get("filter") or {}
        if not isinstance(filt, dict) or _contains_forbidden_mongo_op(filt):
            raise ValueError("MongoDB filter must be a safe JSON object without JS execution operators")
        return str(spec["collection"]).strip(), filt
    if any(ch.isspace() for ch in raw) or raw.startswith("$"):
        raise ValueError("MongoDB table target must be a collection name or JSON {'collection': ..., 'filter': {...}}")
    return raw, {}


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


def _build_s3_connector_client(config: Dict[str, Any]):
    import boto3

    kwargs: Dict[str, Any] = {"region_name": config.get("region", "us-east-1")}
    endpoint_url = str(config.get("endpoint_url") or "").strip()
    if endpoint_url:
        kwargs["endpoint_url"] = network_security.validate_outbound_url(
            endpoint_url,
            allow_private=_allow_private_egress(),
            resolve_dns=True,
        )
    if config.get("access_key"):
        kwargs["aws_access_key_id"] = config["access_key"]
    if config.get("secret_key"):
        kwargs["aws_secret_access_key"] = config["secret_key"]
    return boto3.client("s3", **kwargs)


def _fetch_s3_bytes(config: Dict[str, Any]) -> bytes:
    bucket, key = _parse_s3_location(config)
    client = _build_s3_connector_client(config)
    obj = client.get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read(network_security.MAX_HTTP_CSV_BYTES + 1)
    if len(body) > network_security.MAX_HTTP_CSV_BYTES:
        raise ValueError("S3 Parquet object exceeds maximum allowed import size")
    return body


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
            client = _build_s3_connector_client(config)
            client.head_object(Bucket=bucket, Key=key)
        elif connector_type == "http_csv":
            allow_priv = _allow_private_egress()
            url = network_security.validate_outbound_url(
                str(config.get("url") or ""),
                allow_private=allow_priv,
                resolve_dns=True,
            )
            with network_security.create_safe_sync_client(timeout=8.0, allow_private=allow_priv) as client:
                r = client.head(url)
                if 300 <= r.status_code < 400:
                    raise ValueError("Outbound HTTP redirects are blocked for security")
                if r.status_code >= 400:
                    with client.stream("GET", url) as gr:
                        if 300 <= gr.status_code < 400:
                            raise ValueError("Outbound HTTP redirects are blocked for security")
                        gr.raise_for_status()
        elif connector_type == "mongodb":
            client, _ = _connect_mongo(config)
            try:
                client.admin.command("ping")
            finally:
                client.close()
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

    if connector_type == "mongodb":
        client, mdb = _connect_mongo(config)
        try:
            return sorted(c for c in mdb.list_collection_names() if not str(c).startswith("system."))
        finally:
            client.close()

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
        allow_priv = _allow_private_egress()
        url = network_security.validate_outbound_url(
            str(config.get("url") or sql_or_table or ""),
            allow_private=allow_priv,
            resolve_dns=True,
        )
        with network_security.create_safe_sync_client(timeout=20.0, allow_private=allow_priv) as client:
            raw = network_security.fetch_bounded_bytes(client, url, max_bytes=network_security.MAX_HTTP_CSV_BYTES)
        fname = url.split("?")[0].rsplit("/", 1)[-1] or "remote.csv"
        df = data_service.load_to_polars(raw, fname if "." in fname else "remote.csv")
        return df.head(limit) if limit is not None else df

    if connector_type == "mongodb":
        collection_name, filt = _parse_mongo_query(sql_or_table)
        client, mdb = _connect_mongo(config)
        try:
            cursor = mdb[collection_name].find(filt)
            if limit is not None:
                cursor = cursor.limit(max(1, int(limit)))
            docs = [_sanitize_mongo_value(doc) for doc in cursor]
        finally:
            client.close()
        if not docs:
            return pl.DataFrame()
        pdf = pd.json_normalize(docs, sep="_")
        return pl.from_pandas(pdf)

    raise ValueError(f"Unsupported connector type: {connector_type}")


def preview_query(
    connector_type: str,
    config: Dict[str, Any],
    sql_or_table: str,
    limit: int = 50,
) -> Dict[str, Any]:
    df = snapshot_to_polars(connector_type, config, sql_or_table, limit=min(max(1, limit), 500))
    return data_service.get_preview(df, max_rows=limit)

