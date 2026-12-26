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
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlparse, urlunparse

import httpx
import pandas as pd
import polars as pl
import sqlglot
from sqlglot import exp

from config import settings
from services import auth_service, data_service, network_security
from services.http_safety import redact_sensitive_text, safe_internal_error_detail

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_SQL_NODES: Tuple[type, ...] = tuple(
    t
    for t in (
        getattr(exp, "Drop", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Create", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Command", None),
        getattr(exp, "Set", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Use", None),
        getattr(exp, "Into", None),
        getattr(exp, "Copy", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Export", None),
        getattr(exp, "Lock", None),
    )
    if t is not None
)
_ALLOWED_QUERY_ROOTS: Tuple[type, ...] = tuple(
    t
    for t in (
        getattr(exp, "Select", None),
        getattr(exp, "Union", None),
        getattr(exp, "Intersect", None),
        getattr(exp, "Except", None),
    )
    if t is not None
)
_FORBIDDEN_SQL_FUNCTIONS = frozenset({
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "pg_ls_logdir",
    "pg_ls_waldir",
    "pg_ls_tmpdir",
    "lo_import",
    "lo_export",
    "lo_get",
    "lo_put",
    "copy_to",
    "copy_from",
    "load_file",
    "load_extension",
    "install",
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_text",
    "read_blob",
    "glob",
    "http_get",
    "http_post",
    "sqlite_attach",
    "fts3_tokenizer",
    "dblink",
    "dblink_connect",
    "dblink_exec",
    "query_to_xml",
    "getenv",
    "current_setting",
    "set_config",
})
_FORBIDDEN_FUNC_PREFIXES = ("pg_read_", "pg_ls_", "read_", "write_", "duckdb_", "sqlite_", "lo_")
_DIALECT_MAP = {
    "postgres": "postgres",
    "postgresql": "postgres",
    "mysql": "mysql",
    "sqlite": "sqlite",
}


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


def _build_read_query(sql_or_table: str, limit: int | None = None, *, dialect: Optional[str] = None) -> str:
    """Validate SQL/table reference with sqlglot AST allowlist and enforce row limit via subquery."""
    raw = (sql_or_table or "").strip()
    while raw.endswith(";"):
        raw = raw[:-1].rstrip()
    if not raw:
        raise ValueError("Table name or SQL SELECT query is required")

    sql_dialect = _DIALECT_MAP.get((dialect or "").strip().lower())
    if _SAFE_IDENT_RE.match(raw):
        clean_sql = f'SELECT * FROM "{raw}"' if sql_dialect != "mysql" else f"SELECT * FROM `{raw}`"
    else:
        try:
            statements = sqlglot.parse(raw, read=sql_dialect)
        except Exception as e:
            raise ValueError(f"Invalid read-only SQL query syntax: {e}") from e

        non_empty = [s for s in statements if s is not None]
        if len(non_empty) != 1:
            raise ValueError("Multiple or empty SQL statements are not allowed")

        stmt = non_empty[0]
        if not isinstance(stmt, _ALLOWED_QUERY_ROOTS):
            raise ValueError("Only read-only SELECT queries are allowed")

        for node in stmt.walk():
            if _FORBIDDEN_SQL_NODES and isinstance(node, _FORBIDDEN_SQL_NODES):
                raise ValueError(f"Disallowed SQL operation '{type(node).__name__}': only read-only SELECT queries are allowed")
            if isinstance(node, (exp.Anonymous, exp.Func)):
                fn_name = (
                    str(node.name or "").strip().lower()
                    if isinstance(node, exp.Anonymous)
                    else (node.sql_name().strip().lower() if hasattr(node, "sql_name") else "")
                )
                if fn_name in _FORBIDDEN_SQL_FUNCTIONS or any(fn_name.startswith(p) for p in _FORBIDDEN_FUNC_PREFIXES):
                    raise ValueError(f"Disallowed SQL function '{fn_name}' in read-only connector query")

        clean_sql = stmt.sql(dialect=sql_dialect)

    if limit is not None:
        safe_limit = max(1, int(limit))
        return f"SELECT * FROM ({clean_sql}) AS _autosage_subq LIMIT {safe_limit}"
    return clean_sql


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


_FORBIDDEN_LIBPQ_PARAMS = frozenset({
    "host",
    "hostaddr",
    "passfile",
    "service",
    "sslkey",
    "sslcert",
    "sslrootcert",
    "sslcrl",
    "sslpassword",
    "krbsrvname",
})
_SAFE_LIBPQ_PARAMS = frozenset({"sslmode", "application_name", "connect_timeout", "target_session_attrs"})


def _split_authority_uri(uri: str) -> Tuple[str, str, str, str, str, str]:
    """Split URI into (scheme, user, password, authority_hosts, dbname_path, query)."""
    raw = (uri or "").strip()
    if "://" not in raw:
        raise ValueError("Connection URI must include a scheme (e.g. postgresql:// or mongodb://)")
    scheme, rest = raw.split("://", 1)
    cut_candidates = [idx for idx in (rest.find("/"), rest.find("?")) if idx >= 0]
    cut = min(cut_candidates) if cut_candidates else len(rest)
    authority = rest[:cut]
    tail = rest[cut:]
    if "?" in tail:
        path_part, query_part = tail.split("?", 1)
    else:
        path_part, query_part = tail, ""

    user = ""
    password = ""
    hosts_raw = authority
    if "@" in authority:
        userinfo, hosts_raw = authority.rsplit("@", 1)
        if ":" in userinfo:
            raw_u, raw_p = userinfo.split(":", 1)
            user = unquote(raw_u)
            password = unquote(raw_p)
        else:
            user = unquote(userinfo)

    return scheme.lower(), user, password, hosts_raw, path_part.lstrip("/"), query_part


def _prepare_postgres_connect_kwargs(config: Dict[str, Any], allow_priv: bool) -> Dict[str, Any]:
    """Parse single or multi-host Postgres URI/dict, validate IPs, and return libpq host+hostaddr kwargs."""
    uri = str(config.get("uri") or "").strip()
    extra_params: Dict[str, Any] = {}
    if uri:
        scheme, user, password, hosts_raw, dbname, query_part = _split_authority_uri(uri)
        if scheme not in ("postgres", "postgresql"):
            raise ValueError("PostgreSQL URI must start with postgresql:// or postgres://")
        seeds = network_security.parse_authority_hosts(hosts_raw, 5432)
        for k, v in parse_qsl(query_part, keep_blank_values=True):
            kl = k.strip().lower()
            if kl in _FORBIDDEN_LIBPQ_PARAMS:
                raise ValueError(f"PostgreSQL URI parameter '{k}' is not permitted for security")
            if kl in _SAFE_LIBPQ_PARAMS:
                extra_params[kl] = v
        dbname = dbname or str(config.get("database") or "postgres")
        user = user or str(config.get("username") or config.get("user") or "postgres")
        password = password or str(config.get("password") or "")
    else:
        raw_host = str(config.get("host") or "localhost")
        default_port = int(config.get("port", 5432))
        seeds = network_security.parse_authority_hosts(raw_host, default_port)
        dbname = str(config.get("database", "postgres"))
        user = str(config.get("username", config.get("user", "postgres")))
        password = str(config.get("password", ""))
        if config.get("sslmode"):
            extra_params["sslmode"] = str(config["sslmode"])

    pinned_ips: List[str] = []
    hosts: List[str] = []
    ports: List[str] = []
    for h, p in seeds:
        pinned = network_security.resolve_and_validate_ip(h, port=p, allow_private=allow_priv)
        hosts.append(h.strip().strip("[]"))
        pinned_ips.append(pinned)
        ports.append(str(p))

    port_val: Any = int(ports[0]) if len(ports) == 1 else ",".join(ports)
    kwargs: Dict[str, Any] = {
        "host": ",".join(hosts),
        "hostaddr": ",".join(pinned_ips),
        "port": port_val,
        "dbname": dbname,
        "user": user,
        "password": password,
        "connect_timeout": int(extra_params.pop("connect_timeout", 8)),
    }
    kwargs.update(extra_params)
    return kwargs


def _prepare_mysql_connect_kwargs(config: Dict[str, Any], allow_priv: bool) -> Dict[str, Any]:
    uri = str(config.get("uri") or "").strip()
    if uri:
        scheme, user, password, hosts_raw, dbname, _ = _split_authority_uri(uri)
        if scheme not in ("mysql", "mysql+pymysql"):
            raise ValueError("MySQL URI must start with mysql://")
        seeds = network_security.parse_authority_hosts(hosts_raw, 3306)
        user = user or "root"
    else:
        raw_host = str(config.get("host") or "localhost")
        default_port = int(config.get("port", 3306))
        seeds = network_security.parse_authority_hosts(raw_host, default_port)
        dbname = str(config.get("database", ""))
        user = str(config.get("username", config.get("user", "root")))
        password = str(config.get("password", ""))

    h, p = seeds[0]
    for sh, sp in seeds:
        network_security.resolve_and_validate_ip(sh, port=sp, allow_private=allow_priv)
    pinned_ip = network_security.resolve_and_validate_ip(h, port=p, allow_private=allow_priv)
    return {
        "host": pinned_ip,
        "port": p,
        "database": dbname,
        "user": user,
        "password": password,
        "connect_timeout": 8,
    }


def _validate_s3_endpoint(endpoint_url: str, allow_priv: bool) -> str:
    validated = network_security.validate_outbound_url(endpoint_url, allow_private=allow_priv, resolve_dns=True)
    parsed = urlparse(validated)
    host = (parsed.hostname or "").lower().strip("[]")
    host_port = f"{host}:{parsed.port}" if parsed.port else host
    allowed = settings.s3_connector_allowed_hosts_list
    if allowed:
        if host not in allowed and host_port not in allowed:
            raise ValueError(f"Custom S3 endpoint host '{host}' is not in S3_CONNECTOR_ALLOWED_HOSTS")
    elif settings.is_production and not allow_priv:
        raise ValueError("Custom S3 endpoints are disabled in production unless allowlisted in S3_CONNECTOR_ALLOWED_HOSTS")
    return validated


def _prepare_mongo_connect_spec(config: Dict[str, Any], allow_priv: bool) -> Tuple[str, str, Dict[str, Any]]:
    """
    Validate MongoDB URI or host/port against SSRF & SDAM internal pivoting.
    Returns `(uri_or_host, db_name, client_kwargs)`.
    """
    allowed_srv = settings.mongodb_srv_allowed_hosts_list
    uri = str(config.get("uri") or "").strip()
    if uri:
        scheme, user, password, hosts_raw, path_db, query_part = _split_authority_uri(uri)
        qparams = dict((k.lower(), v) for k, v in parse_qsl(query_part, keep_blank_values=True))
        uses_tls = qparams.get("tls", "").lower() == "true" or qparams.get("ssl", "").lower() == "true"
        db_name = path_db or str(config.get("database") or "").strip() or "test"

        if scheme == "mongodb+srv":
            if ":" in hosts_raw or "," in hosts_raw:
                raise ValueError("mongodb+srv:// URI must contain a single SRV hostname without ports")
            srv_host = hosts_raw.strip().lower()
            network_security.validate_outbound_host(srv_host, allow_private=allow_priv, resolve_dns=False)
            if (settings.is_production or not allow_priv) and srv_host not in allowed_srv:
                raise ValueError(
                    "mongodb+srv:// is blocked in strict SSRF mode unless allowlisted in MONGODB_SRV_ALLOWED_HOSTS"
                )
            return uri, db_name, {"serverSelectionTimeoutMS": 5000, "connectTimeoutMS": 5000}

        if scheme != "mongodb":
            raise ValueError("MongoDB URI must use mongodb:// or mongodb+srv://")

        seeds = network_security.parse_authority_hosts(hosts_raw, 27017)
        pinned_seeds: List[Tuple[str, int, str]] = []
        for h, p in seeds:
            pinned = network_security.resolve_and_validate_ip(h, port=p, allow_private=allow_priv)
            pinned_seeds.append((h.strip().strip("[]").lower(), p, pinned))

        if len(pinned_seeds) > 1 and (settings.is_production or not allow_priv):
            if not all(h in allowed_srv for h, _, _ in pinned_seeds):
                raise ValueError(
                    "Multi-host MongoDB replica set URIs require host allowlisting in MONGODB_SRV_ALLOWED_HOSTS"
                )

        if not uses_tls:
            # Rewrite seed hosts to validated pinned IPs + lock directConnection on single host to prevent SDAM pivot
            def _fmt_seed(ip_str: str, port_int: int) -> str:
                return f"[{ip_str}]:{port_int}" if ":" in ip_str else f"{ip_str}:{port_int}"

            auth_prefix = ""
            if user or password:
                auth_prefix = f"{quote(user, safe='')}:{quote(password, safe='')}@"
            pinned_authority = auth_prefix + ",".join(_fmt_seed(ip, prt) for _, prt, ip in pinned_seeds)
            path_suffix = f"/{path_db}" if path_db else "/"
            q_suffix = f"?{query_part}" if query_part else ""
            safe_uri = f"mongodb://{pinned_authority}{path_suffix}{q_suffix}"
            kw: Dict[str, Any] = {"serverSelectionTimeoutMS": 5000, "connectTimeoutMS": 5000}
            if len(pinned_seeds) == 1:
                kw["directConnection"] = True
            return safe_uri, db_name, kw

        if settings.is_production and not allow_priv and not all(h in allowed_srv for h, _, _ in pinned_seeds):
            raise ValueError(
                "TLS MongoDB URIs require MONGODB_SRV_ALLOWED_HOSTS allowlisting in production"
            )
        kw_tls: Dict[str, Any] = {"serverSelectionTimeoutMS": 5000, "connectTimeoutMS": 5000}
        if len(pinned_seeds) == 1:
            kw_tls["directConnection"] = True
        return uri, db_name, kw_tls

    host = str(config.get("host", "localhost"))
    port = int(config.get("port", 27017))
    pinned_ip = network_security.resolve_and_validate_ip(host, port=port, allow_private=allow_priv)
    db_name = str(config.get("database") or "test").strip()
    kw_dict: Dict[str, Any] = {
        "host": pinned_ip,
        "port": port,
        "directConnection": True,
        "serverSelectionTimeoutMS": 5000,
        "connectTimeoutMS": 5000,
    }
    user = config.get("username", config.get("user"))
    password = config.get("password")
    if user:
        kw_dict["username"] = user
        kw_dict["password"] = password or ""
    return "", db_name, kw_dict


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
            _validate_s3_endpoint(ep_url, allow_priv)
    elif connector_type == "postgres":
        _prepare_postgres_connect_kwargs(config, allow_priv)
    elif connector_type == "mysql":
        _prepare_mysql_connect_kwargs(config, allow_priv)
    elif connector_type == "mongodb":
        _prepare_mongo_connect_spec(config, allow_priv)


def _connect_sql(connector_type: str, config: Dict[str, Any]):
    allow_priv = _allow_private_egress()
    if connector_type == "sqlite":
        db_path = resolve_safe_sqlite_path(config)
        if db_path == ":memory:":
            conn = sqlite3.connect(":memory:", timeout=10)
            conn.execute("PRAGMA query_only = ON")
            return conn
        resolved = pathlib.Path(db_path)
        if not resolved.is_file():
            raise ValueError(f"SQLite file not found: {resolved.name}")
        conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=10)
        conn.execute("PRAGMA query_only = ON")
        return conn

    if connector_type == "postgres":
        import psycopg2

        kwargs = _prepare_postgres_connect_kwargs(config, allow_priv)
        conn = psycopg2.connect(**kwargs)
        conn.set_session(readonly=True, autocommit=False)
        return conn

    if connector_type == "mysql":
        import pymysql

        kwargs = _prepare_mysql_connect_kwargs(config, allow_priv)
        conn = pymysql.connect(**kwargs)
        cur = conn.cursor()
        try:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute("START TRANSACTION READ ONLY")
        finally:
            cur.close()
        return conn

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
    safe_uri, db_name, kwargs = _prepare_mongo_connect_spec(config, allow_priv)
    if safe_uri:
        client = MongoClient(safe_uri, **kwargs)
    else:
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
    from botocore.config import Config

    boto_cfg = Config(retries={"max_attempts": 1}, connect_timeout=5, read_timeout=15)
    kwargs: Dict[str, Any] = {"region_name": config.get("region", "us-east-1"), "config": boto_cfg}
    endpoint_url = str(config.get("endpoint_url") or "").strip()
    if endpoint_url:
        kwargs["endpoint_url"] = _validate_s3_endpoint(endpoint_url, _allow_private_egress())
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
    except ValueError as e:
        return {
            "ok": False,
            "message": redact_sensitive_text(e),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    except Exception as e:
        safe_internal_error_detail(f"Connector connection test failed ({connector_type})", e)
        return {
            "ok": False,
            "message": f"Connection to {connector_type} failed (verify host, port, credentials, and network access)",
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
        query = _build_read_query(sql_or_table, limit=limit, dialect=connector_type)
        conn = _connect_sql(connector_type, config)
        try:
            pdf = pd.read_sql_query(query, conn)
        finally:
            try:
                conn.rollback()
            except Exception:
                pass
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

