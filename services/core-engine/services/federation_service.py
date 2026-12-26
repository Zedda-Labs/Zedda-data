"""
AutoSage Core Engine — Live Cross-DB Federation Engine (Phase C)
Executes multi-source SQL joins across PostgreSQL, MySQL, SQLite, S3 Parquet, HTTP CSV,
MongoDB, and Project Datasets inside an isolated DuckDB session via `ATTACH ... READ_ONLY`
with automatic Arrow/Connector fallback and `sqlglot` AST security validation.
"""

import logging
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote, urlparse

import duckdb
import polars as pl

from config import settings
from services import connector_service, network_security, visual_sql_service

logger = logging.getLogger("autosage.federation")


def _active_sqlite_db_path() -> Optional[pathlib.Path]:
    """Return resolved filesystem path of AutoSage's active SQLite metadata DB, if any."""
    return connector_service._active_sqlite_db_path()


def _guard_sqlite_internal_db(db_path: str) -> None:
    """Block SQLite attachment targeting AutoSage's own internal metadata/credentials database."""
    if not db_path or db_path == ":memory:":
        return
    if "\x00" in db_path or "?" in db_path or "#" in db_path or "%" in db_path or db_path.lower().startswith("file:"):
        raise ValueError("Unsafe SQLite URI syntax is not permitted")
    target = pathlib.Path(db_path).expanduser().resolve()
    internal = _active_sqlite_db_path()
    if internal is not None and target == internal:
        raise ValueError("Attaching the internal metadata SQLite database is not permitted")


def _esc_sql_str(val: str) -> str:
    return str(val).replace("'", "''")


def _validate_table_ref_parts(table_name: str) -> List[str]:
    raw = (table_name or "").strip().strip('"').strip("`")
    if not raw:
        raise ValueError("Table or collection name is required for connection node")
    parts = [p.strip() for p in raw.split(".")]
    if len(parts) > 2 or any(not visual_sql_service._SAFE_IDENT_RE.match(p) for p in parts):
        raise ValueError(f"Unsafe or unsupported table identifier '{table_name}'")
    return parts


def _try_load_duckdb_extension(con: duckdb.DuckDBPyConnection, ext_name: str) -> bool:
    try:
        con.execute(f"LOAD {ext_name}")
        return True
    except Exception:
        pass
    try:
        con.execute(f"INSTALL {ext_name}; LOAD {ext_name}")
        return True
    except Exception as e:
        logger.debug(f"DuckDB extension '{ext_name}' unavailable offline ({e}); using Arrow fallback")
        return False


def _encode_uri_credentials(uri: str) -> str:
    """Percent-encode special characters (@, :, #, /) inside URI userinfo idempotently."""
    raw = (uri or "").strip()
    if "://" not in raw:
        return raw
    scheme, rest = raw.split("://", 1)
    if "@" not in rest:
        return raw
    userinfo, host_and_path = rest.rsplit("@", 1)
    if ":" in userinfo:
        user, pwd = userinfo.split(":", 1)
        enc_user = quote(unquote(user), safe="")
        enc_pwd = quote(unquote(pwd), safe="")
        return f"{scheme}://{enc_user}:{enc_pwd}@{host_and_path}"
    return f"{scheme}://{quote(unquote(userinfo), safe='')}@{host_and_path}"


def _format_mysql_kv(val: Any) -> str:
    """Format a libmysql key=value token safely when spaces or quotes are present."""
    s = str(val or "")
    if not s or any(ch.isspace() or ch in ("'", '"', "\\") for ch in s):
        escaped = s.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"
    return s


def _build_attach_dsn(connector_type: str, cfg: Dict[str, Any]) -> str:
    uri = str(cfg.get("uri") or "").strip()
    if uri:
        return _encode_uri_credentials(uri)
    if connector_type == "postgres":
        raw_host = str(cfg.get("host", "localhost")).strip()
        port = int(cfg.get("port", 5432))
        if any(c in raw_host for c in ("@", "?", "#", "/", "\\", " ", "\t", "\n", "\r", "\x00")):
            raise ValueError(f"Unsafe characters in PostgreSQL host: {raw_host!r}")
        network_security.validate_outbound_host(
            raw_host,
            port=port,
            allow_private=True,
            resolve_dns=False,
        )
        host_fmt = f"[{raw_host.strip('[]')}]" if ":" in raw_host else raw_host
        db_name = quote(unquote(str(cfg.get("database", "postgres"))), safe="")
        user = quote(unquote(str(cfg.get("username", cfg.get("user", "postgres")))), safe="")
        pwd = quote(unquote(str(cfg.get("password", ""))), safe="")
        return f"postgresql://{user}:{pwd}@{host_fmt}:{port}/{db_name}"
    if connector_type == "mysql":
        host = _format_mysql_kv(cfg.get("host", "localhost"))
        port = int(cfg.get("port", 3306))
        db = _format_mysql_kv(cfg.get("database", ""))
        user = _format_mysql_kv(cfg.get("username", cfg.get("user", "root")))
        pwd = _format_mysql_kv(cfg.get("password", ""))
        return f"host={host} user={user} password={pwd} port={port} database={db}"
    raise ValueError(f"Unsupported ATTACH connector type: {connector_type}")


def _describe_relation(con: duckdb.DuckDBPyConnection, rel_sql: str) -> List[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {rel_sql} LIMIT 0").fetchall()
    return [str(r[0]) for r in rows]


def _describe_and_bound_rel(
    con: duckdb.DuckDBPyConnection,
    raw_rel_sql: str,
    source_row_limit: int,
) -> Tuple[str, List[str]]:
    """Inspect column schema and wrap external relation in a strict LIMIT subquery."""
    cols = _describe_relation(con, raw_rel_sql)
    safe_limit = max(1, min(int(source_row_limit or 25000), 250000))
    return f"(SELECT * FROM {raw_rel_sql} LIMIT {safe_limit})", cols


def _stage_via_connector_arrow(
    con: duckdb.DuckDBPyConnection,
    staging_name: str,
    connector_type: str,
    cfg: Dict[str, Any],
    table_target: str,
    source_row_limit: int,
    mode_label: str,
) -> Tuple[str, List[str], str]:
    df = connector_service.snapshot_to_polars(connector_type, cfg, table_target, limit=source_row_limit)
    con.register(staging_name, df)
    return visual_sql_service._quote_ident(staging_name), list(df.columns), mode_label


_SQL_ATTACH_META: Dict[str, Tuple[str, str]] = {
    "sqlite": ("sqlite", "SQLITE"),
    "postgres": ("postgres", "POSTGRES"),
    "mysql": ("mysql", "MYSQL"),
}


def _strict_federation_network_mode() -> bool:
    """Disable native C++ DuckDB network extensions unless private egress is explicitly allowed in non-prod."""
    return settings.is_production or not bool(getattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False))


def _attach_sql_catalog(
    con: duckdb.DuckDBPyConnection,
    *,
    ctype: str,
    cfg: Dict[str, Any],
    table_name: str,
    catalog_alias: str,
    staging_name: str,
    source_row_limit: int,
) -> Tuple[str, List[str], str]:
    """Bind a SQLite, PostgreSQL, or MySQL table via DuckDB ATTACH READ_ONLY with Arrow fallback."""
    parts = _validate_table_ref_parts(table_name)
    ext, duck_type = _SQL_ATTACH_META[ctype]

    if ctype == "sqlite":
        db_path = connector_service.resolve_safe_sqlite_path(cfg)
        _guard_sqlite_internal_db(db_path)
        if db_path != ":memory:" and not pathlib.Path(db_path).is_file():
            raise ValueError(f"SQLite file not found: {pathlib.Path(db_path).name}")
        attach_target = pathlib.Path(db_path).as_posix() if db_path != ":memory:" else db_path
        fallback_tbl = parts[-1]
    else:
        connector_service.validate_connector_network_config(ctype, cfg)
        fallback_tbl = ".".join(parts)
        if _strict_federation_network_mode():
            # Force pinned Python connector -> Arrow staging; avoid unpinned DuckDB C++ network driver.
            return _stage_via_connector_arrow(con, staging_name, ctype, cfg, fallback_tbl, source_row_limit, "arrow_fallback")
        attach_target = _build_attach_dsn(ctype, cfg)

    if _try_load_duckdb_extension(con, ext):
        try:
            q_alias = visual_sql_service._quote_ident(catalog_alias)
            con.execute(f"ATTACH '{_esc_sql_str(attach_target)}' AS {q_alias} (TYPE {duck_type}, READ_ONLY)")
            raw_rel = ".".join([q_alias] + [visual_sql_service._quote_ident(p) for p in parts])
            bounded_rel, cols = _describe_and_bound_rel(con, raw_rel, source_row_limit)
            return bounded_rel, cols, "duckdb_attach"
        except Exception as e:
            from services.http_safety import redact_sensitive_text
            logger.warning(f"DuckDB {duck_type} ATTACH fallback triggered ({redact_sensitive_text(e)})")

    return _stage_via_connector_arrow(con, staging_name, ctype, cfg, fallback_tbl, source_row_limit, "arrow_fallback")


def _bind_connection_node(
    con: duckdb.DuckDBPyConnection,
    idx: int,
    node_spec: Dict[str, Any],
    source_row_limit: int,
) -> Tuple[str, List[str], str]:
    """
    Attach a remote database/catalog directly in DuckDB (`ATTACH ... READ_ONLY`) when native
    extensions are available, or stage safely as a bounded Arrow relation for NoSQL/offline sources.
    Returns `(duckdb_relation_sql, column_names, execution_mode)`.
    """
    ctype = str(node_spec["connector_type"])
    cfg = dict(node_spec.get("config") or {})
    table_name = str(node_spec.get("table_name") or "").strip()
    catalog_alias = f"fed_cat_{idx}"
    staging_name = f"_fed_stage_{idx}"

    if ctype == "mongodb":
        target = table_name or str(cfg.get("collection") or "").strip()
        if not target:
            raise ValueError("MongoDB node requires collection name in table_name")
        return _stage_via_connector_arrow(con, staging_name, "mongodb", cfg, target, source_row_limit, "mongo_arrow_federated")

    if ctype in _SQL_ATTACH_META:
        return _attach_sql_catalog(
            con,
            ctype=ctype,
            cfg=cfg,
            table_name=table_name,
            catalog_alias=catalog_alias,
            staging_name=staging_name,
            source_row_limit=source_row_limit,
        )

    if ctype == "s3_parquet":
        connector_service.validate_connector_network_config("s3_parquet", cfg)
        bucket, key = connector_service._parse_s3_location(cfg)
        s3_uri = f"s3://{bucket}/{key}"
        ep_url = str(cfg.get("endpoint_url") or "").strip()
        if not _strict_federation_network_mode() and _try_load_duckdb_extension(con, "httpfs"):
            try:
                region = _esc_sql_str(str(cfg.get("region") or "us-east-1"))
                ak = _esc_sql_str(str(cfg.get("access_key") or ""))
                sk = _esc_sql_str(str(cfg.get("secret_key") or ""))
                secret_parts = [f"TYPE S3", f"REGION '{region}'"]
                if ak:
                    secret_parts.append(f"KEY_ID '{ak}'")
                if sk:
                    secret_parts.append(f"SECRET '{sk}'")
                if ep_url:
                    parsed_ep = urlparse(ep_url)
                    ep_host = parsed_ep.netloc or ep_url
                    secret_parts.append(f"ENDPOINT '{_esc_sql_str(ep_host)}'")
                    if parsed_ep.scheme == "http":
                        secret_parts.append("USE_SSL false")
                    secret_parts.append("URL_STYLE 'path'")
                con.execute(f"CREATE OR REPLACE TEMP SECRET fed_s3_{idx} ({', '.join(secret_parts)})")
                raw_rel = f"read_parquet('{_esc_sql_str(s3_uri)}')"
                bounded_rel, cols = _describe_and_bound_rel(con, raw_rel, source_row_limit)
                return bounded_rel, cols, "duckdb_attach"
            except Exception as e:
                logger.warning(f"DuckDB httpfs S3 fallback triggered ({e})")
        return _stage_via_connector_arrow(con, staging_name, "s3_parquet", cfg, key, source_row_limit, "arrow_fallback")

    if ctype == "http_csv":
        url = str(cfg.get("url") or table_name or "").strip()
        return _stage_via_connector_arrow(con, staging_name, "http_csv", cfg, url, source_row_limit, "arrow_fallback")

    raise ValueError(f"Unsupported federated connector type: {ctype}")


def execute_federated_join(
    node_specs: List[Dict[str, Any]],
    graph: Dict[str, Any],
    *,
    preview_limit: Optional[int] = None,
    source_row_limit: int = 25000,
) -> Dict[str, Any]:
    """
    Execute a live cross-DB federated join over mixed Project Datasets and saved external DataConnections.
    Returns redacted `sql` (zero credentials), `execution_modes` per alias, `columns`, `rows`, `latency_ms`.
    """
    t0 = time.perf_counter()
    table_schemas: Dict[str, List[str]] = {}
    table_refs: Dict[str, str] = {}
    execution_modes: Dict[str, str] = {}

    with duckdb.connect() as con:
        visual_sql_service._apply_duckdb_sandbox(con)

        for idx, spec in enumerate(node_specs):
            alias = spec["alias"]
            if spec["kind"] == "dataset":
                df: pl.DataFrame = spec["dataframe"]
                stage_name = f"_fed_ds_{idx}"
                con.register(stage_name, df)
                table_schemas[alias] = list(df.columns)
                table_refs[alias] = visual_sql_service._quote_ident(stage_name)
                execution_modes[alias] = "parquet_dataset"
            else:
                rel_sql, cols, mode = _bind_connection_node(con, idx, spec, source_row_limit)
                if not cols:
                    raise ValueError(f"Connection table '{spec.get('table_name')}' returned zero columns or no rows")
                table_schemas[alias] = cols
                table_refs[alias] = rel_sql
                execution_modes[alias] = mode

        # Compile user-visible redacted SQL (alias-only) and internal executable federated SQL
        display_sql, params, _ = visual_sql_service.compile_visual_join_sql(graph, table_schemas)
        exec_sql, _, _ = visual_sql_service.compile_visual_join_sql(graph, table_schemas, table_refs=table_refs)

        if preview_limit is not None:
            exec_sql = f"{exec_sql} LIMIT {int(preview_limit)}"

        result_df = visual_sql_service._run_duckdb_polars(con, exec_sql, params)
        col_names = list(result_df.columns)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rows = [
        {col_names[i]: visual_sql_service._coerce_value(row[i]) for i in range(len(col_names))}
        for row in result_df.head(preview_limit or 50).rows()
    ]
    return {
        "sql": display_sql,
        "columns": col_names,
        "rows": rows,
        "row_count": int(result_df.height),
        "execution_modes": execution_modes,
        "latency_ms": latency_ms,
        "dataframe": result_df,
    }
