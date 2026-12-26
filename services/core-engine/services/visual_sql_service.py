"""
AutoSage Core Engine — Safe SQL AST Compiler & Visual Join Service (Phase B)
Compiles React Flow join graphs and low-code SQL expressions through `sqlglot` AST inspection
with strict statement/function/column allowlists and zero arbitrary SQL execution risk.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb
import polars as pl
import sqlglot
from sqlglot import exp

_ALLOWED_SCALAR_FUNCS = {
    "abs", "round", "floor", "ceil", "ceiling", "sqrt", "ln", "log", "log10", "exp", "power", "pow",
    "coalesce", "nullif", "ifnull", "greatest", "least",
    "lower", "upper", "trim", "ltrim", "rtrim", "length", "strlen", "substr", "substring", "concat", "replace",
    "year", "month", "day", "hour", "minute", "second", "dayofweek",
    "cast", "try_cast", "if",
}

_FORBIDDEN_AST_TYPES = (
    exp.Drop,
    exp.Alter,
    exp.Delete,
    exp.Insert,
    exp.Update,
    exp.Create,
    exp.Command,
    exp.Attach,
    exp.Detach,
    exp.Pragma,
    exp.Subquery,
    exp.Select,
    exp.Union,
    exp.With,
    exp.Into,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Use,
)

# `Copy` exists in newer sqlglot versions; include dynamically if present
if hasattr(exp, "Copy"):
    _FORBIDDEN_AST_TYPES = _FORBIDDEN_AST_TYPES + (exp.Copy,)  # type: ignore[assignment]

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _safe_alias(raw: Optional[str], fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", (raw or "").strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        return fallback
    return cleaned[:48]


def _coerce_value(v: Any) -> Any:
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and (v != v):
        return None
    return v


_ALLOWED_SCALAR_FUNC_AST_TYPES = tuple(
    t
    for t in (
        getattr(exp, "Abs", None),
        getattr(exp, "Round", None),
        getattr(exp, "Floor", None),
        getattr(exp, "Ceil", None),
        getattr(exp, "Sqrt", None),
        getattr(exp, "Ln", None),
        getattr(exp, "Log", None),
        getattr(exp, "Exp", None),
        getattr(exp, "Pow", None),
        getattr(exp, "Coalesce", None),
        getattr(exp, "Nullif", None),
        getattr(exp, "Greatest", None),
        getattr(exp, "Least", None),
        getattr(exp, "Lower", None),
        getattr(exp, "Upper", None),
        getattr(exp, "Trim", None),
        getattr(exp, "Length", None),
        getattr(exp, "Substring", None),
        getattr(exp, "Concat", None),
        getattr(exp, "Year", None),
        getattr(exp, "Month", None),
        getattr(exp, "Day", None),
        getattr(exp, "Cast", None),
        getattr(exp, "TryCast", None),
        getattr(exp, "Case", None),
        getattr(exp, "If", None),
    )
    if t is not None
)


def _apply_duckdb_sandbox(con: duckdb.DuckDBPyConnection) -> None:
    """Apply fail-closed DuckDB security lockdown (no external file/HTTP access or extension loading)."""
    con.execute("SET allow_community_extensions = false")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")


def validate_safe_expression(
    expr_sql: str,
    allowed_columns: Optional[Set[str]] = None,
    allowed_tables: Optional[Set[str]] = None,
) -> str:
    """Parse and strictly validate a scalar SQL expression via `sqlglot` AST inspection."""
    raw = (expr_sql or "").strip()
    if not raw:
        raise ValueError("SQL expression cannot be empty")
    if ";" in raw or "--" in raw or "/*" in raw:
        raise ValueError("Semicolons and SQL comments are disallowed in expressions")

    try:
        parsed_list = sqlglot.parse(raw, read="duckdb")
    except Exception as e:
        raise ValueError(f"Invalid SQL expression syntax: {e}")

    if len(parsed_list) != 1 or parsed_list[0] is None:
        raise ValueError("Expected a single scalar SQL expression")

    node = parsed_list[0]
    for child in node.walk():
        if isinstance(child, _FORBIDDEN_AST_TYPES):
            raise ValueError(f"Forbidden SQL construct in expression: {type(child).__name__}")
        if isinstance(child, exp.Anonymous):
            fn_name = str(child.name or "").lower()
            if fn_name not in _ALLOWED_SCALAR_FUNCS:
                raise ValueError(f"Unsupported or disallowed SQL function: '{fn_name}'")
        elif isinstance(child, exp.Func) and not isinstance(child, exp.Anonymous):
            fn_sql = (child.sql_name() or "").strip().lower() if hasattr(child, "sql_name") else ""
            if fn_sql not in _ALLOWED_SCALAR_FUNCS and not (
                _ALLOWED_SCALAR_FUNC_AST_TYPES and isinstance(child, _ALLOWED_SCALAR_FUNC_AST_TYPES)
            ):
                raise ValueError(f"Unsupported or disallowed SQL function: '{fn_sql or type(child).__name__}'")
        elif isinstance(child, exp.Column):
            if allowed_tables is not None and child.table:
                if child.table not in allowed_tables:
                    raise ValueError(f"Unknown table alias '{child.table}' in expression")
            if allowed_columns is not None:
                col_name = child.name
                qualified = f"{child.table}.{col_name}" if child.table else col_name
                if col_name not in allowed_columns and qualified not in allowed_columns:
                    raise ValueError(f"Unknown column '{qualified}' referenced in expression")

    return node.sql(dialect="duckdb")


def compile_visual_join_sql(
    graph: Dict[str, Any],
    table_schemas: Dict[str, List[str]],
    table_refs: Optional[Dict[str, str]] = None,
) -> Tuple[str, List[Any], List[str]]:
    """
    Compile a visual join graph into an AST-verified parameterized DuckDB SELECT statement.
    Returns `(sql, params, resolved_aliases_order)`.
    """
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    filters = graph.get("filters") or []
    computed = graph.get("computed_columns") or []
    if not nodes:
        raise ValueError("At least one table node is required in the visual join graph")

    alias_to_cols: Dict[str, List[str]] = {}
    alias_order: List[str] = []
    node_selections: Dict[str, Optional[List[str]]] = {}

    for idx, n in enumerate(nodes):
        alias = _safe_alias(n.get("alias"), f"t{idx + 1}")
        if alias in alias_to_cols:
            alias = f"{alias}_{idx + 1}"
        if alias not in table_schemas:
            raise ValueError(f"Missing schema for table alias '{alias}'")
        cols = table_schemas[alias]
        alias_to_cols[alias] = cols
        alias_order.append(alias)
        sel = n.get("selected_columns")
        if sel is not None:
            for c in sel:
                if c not in cols:
                    raise ValueError(f"Selected column '{c}' does not exist in table '{alias}'")
            node_selections[alias] = list(sel)
        else:
            node_selections[alias] = None

    # Validate edges & build JOIN chain
    def _ref(a: str) -> str:
        return (table_refs or {}).get(a) or _quote_ident(a)

    base_alias = alias_order[0]
    from_clause = f"FROM {_ref(base_alias)} AS {_quote_ident(base_alias)}"
    joined_aliases: Set[str] = {base_alias}
    join_clauses: List[str] = []

    join_kw_map = {
        "inner": "INNER JOIN",
        "left": "LEFT JOIN",
        "right": "RIGHT JOIN",
        "outer": "FULL OUTER JOIN",
        "full": "FULL OUTER JOIN",
    }

    pending_edges = list(edges)
    # Attach edges in valid join connectivity order when multi-hop
    while pending_edges:
        progressed = False
        remaining = []
        for edge in pending_edges:
            la = _safe_alias(edge.get("left_alias"), "")
            ra = _safe_alias(edge.get("right_alias"), "")
            lk = str(edge.get("left_key") or "")
            rk = str(edge.get("right_key") or "")
            jtype = str(edge.get("join_type") or "inner").lower()

            if la not in alias_to_cols or ra not in alias_to_cols:
                raise ValueError(f"Join references unknown table alias ({la} -> {ra})")
            if lk not in alias_to_cols[la]:
                raise ValueError(f"Left join key '{lk}' not found in '{la}'")
            if rk not in alias_to_cols[ra]:
                raise ValueError(f"Right join key '{rk}' not found in '{ra}'")
            if jtype not in join_kw_map:
                raise ValueError(f"Unsupported join type '{jtype}'")

            if la in joined_aliases and ra not in joined_aliases:
                join_clauses.append(
                    f"{join_kw_map[jtype]} {_ref(ra)} AS {_quote_ident(ra)} "
                    f"ON CAST({_quote_ident(la)}.{_quote_ident(lk)} AS VARCHAR) = "
                    f"CAST({_quote_ident(ra)}.{_quote_ident(rk)} AS VARCHAR)"
                )
                joined_aliases.add(ra)
                progressed = True
            elif ra in joined_aliases and la not in joined_aliases:
                # Flip RIGHT/LEFT appropriately when edge drawn right-to-left
                flipped = {"left": "right", "right": "left"}.get(jtype, jtype)
                join_clauses.append(
                    f"{join_kw_map[flipped]} {_ref(la)} AS {_quote_ident(la)} "
                    f"ON CAST({_quote_ident(la)}.{_quote_ident(lk)} AS VARCHAR) = "
                    f"CAST({_quote_ident(ra)}.{_quote_ident(rk)} AS VARCHAR)"
                )
                joined_aliases.add(la)
                progressed = True
            elif la in joined_aliases and ra in joined_aliases:
                remaining.append(edge)
            else:
                remaining.append(edge)

        if not progressed:
            # Check if any unconnected edges remain
            if remaining:
                raise ValueError("Visual join graph must form a connected tree starting from the first table")
            break
        pending_edges = remaining

    if len(joined_aliases) != len(alias_order):
        missing = sorted(set(alias_order) - joined_aliases)
        raise ValueError(f"All tables must be connected by join edges. Unconnected: {missing}")

    # Build deduplicated SELECT list
    select_parts: List[str] = []
    seen_out_names: Set[str] = set()
    allowed_qualified_cols: Set[str] = set()
    col_occurrences: Dict[str, int] = {}

    for a in alias_order:
        for c in alias_to_cols[a]:
            col_occurrences[c] = col_occurrences.get(c, 0) + 1
            allowed_qualified_cols.add(f"{a}.{c}")

    for c, cnt in col_occurrences.items():
        if cnt == 1:
            allowed_qualified_cols.add(c)

    for a in alias_order:
        sel = node_selections[a]
        cols_for_a = sel if sel is not None else alias_to_cols[a]
        for c in cols_for_a:
            out_name = c if c not in seen_out_names else f"{a}_{c}"
            seen_out_names.add(out_name)
            select_parts.append(f"{_quote_ident(a)}.{_quote_ident(c)} AS {_quote_ident(out_name)}")

    # Validate computed columns via sqlglot AST whitelist
    for comp in computed:
        cname = str(comp.get("name") or "").strip()
        cexpr = str(comp.get("expression") or "").strip()
        if not cname or not _SAFE_IDENT_RE.match(cname):
            raise ValueError(f"Computed column name '{cname}' must be alphanumeric/underscore")
        safe_expr = validate_safe_expression(
            cexpr,
            allowed_columns=allowed_qualified_cols,
            allowed_tables=set(alias_order),
        )
        seen_out_names.add(cname)
        select_parts.append(f"({safe_expr}) AS {_quote_ident(cname)}")

    if not select_parts:
        select_parts = ["*"]

    # Parameterized WHERE filters
    where_clauses: List[str] = []
    params: List[Any] = []
    for f in filters:
        fa = _safe_alias(f.get("alias"), "")
        fc = str(f.get("column") or "")
        op = str(f.get("op") or "eq").lower()
        val = f.get("value")
        if fa not in alias_to_cols or fc not in alias_to_cols[fa]:
            raise ValueError(f"Unknown filter target '{fa}.{fc}'")
        qcol = f"{_quote_ident(fa)}.{_quote_ident(fc)}"
        if op == "eq":
            if val is None:
                where_clauses.append(f"{qcol} IS NULL")
            else:
                where_clauses.append(f"CAST({qcol} AS VARCHAR) = ?")
                params.append(str(val))
        elif op == "neq":
            if val is None:
                where_clauses.append(f"{qcol} IS NOT NULL")
            else:
                where_clauses.append(f"CAST({qcol} AS VARCHAR) != ?")
                params.append(str(val))
        elif op in ("gt", "gte", "lt", "lte"):
            sym = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
            where_clauses.append(f"TRY_CAST({qcol} AS DOUBLE) {sym} ?")
            params.append(float(val))
        elif op == "contains":
            where_clauses.append(f"LOWER(CAST({qcol} AS VARCHAR)) LIKE ?")
            params.append(f"%{str(val or '').lower()}%")
        else:
            raise ValueError(f"Unsupported filter operator '{op}'")

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
    sql = " ".join(
        p for p in [f"SELECT {', '.join(select_parts)}", from_clause, *join_clauses, where_sql] if p
    )
    # Final round-trip parse check via sqlglot guaranteeing single SELECT AST
    parsed_full = sqlglot.parse(sql, read="duckdb")
    if len(parsed_full) != 1 or not isinstance(parsed_full[0], exp.Select):
        raise ValueError("Compiled query failed SELECT AST invariant")

    return parsed_full[0].sql(dialect="duckdb"), params, alias_order


def _run_duckdb_polars(con: duckdb.DuckDBPyConnection, query: str, params: Optional[List[Any]] = None) -> pl.DataFrame:
    """Execute a parameterised DuckDB query and return a Polars DataFrame cleanly across DuckDB versions."""
    if hasattr(con, "sql"):
        rel = con.sql(query, params=params) if params else con.sql(query)
        if hasattr(rel, "pl"):
            return rel.pl()
        if hasattr(rel, "to_arrow_table"):
            return pl.from_arrow(rel.to_arrow_table())
    cur = con.execute(query, params or [])
    for fn_name in ("to_arrow_table", "fetch_arrow_table"):
        fn = getattr(cur, fn_name, None)
        if callable(fn):
            return pl.from_arrow(fn())
    cols = [desc[0] for desc in (cur.description or [])]
    return pl.DataFrame(cur.fetchall(), schema=cols, orient="row")


def execute_visual_join(
    dataframes_by_alias: Dict[str, pl.DataFrame],
    graph: Dict[str, Any],
    *,
    preview_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute an AST-compiled visual join in an isolated external-access-disabled DuckDB session."""
    schemas = {alias: list(df.columns) for alias, df in dataframes_by_alias.items()}
    sql, params, _ = compile_visual_join_sql(graph, schemas)
    exec_sql = f"{sql} LIMIT {int(preview_limit)}" if preview_limit is not None else sql

    with duckdb.connect() as con:
        _apply_duckdb_sandbox(con)
        for alias, df in dataframes_by_alias.items():
            con.register(alias, df)
        result_df = _run_duckdb_polars(con, exec_sql, params)
        col_names = list(result_df.columns)

    rows = [
        {col_names[i]: _coerce_value(row[i]) for i in range(len(col_names))}
        for row in result_df.head(preview_limit or 50).rows()
    ]
    return {
        "sql": sql,
        "columns": col_names,
        "rows": rows,
        "row_count": int(result_df.height),
        "dataframe": result_df,
    }


def evaluate_sql_expression_column(
    df: pl.DataFrame,
    output_column: str,
    expr_sql: str,
) -> pl.DataFrame:
    """Safely evaluate a sqlglot-validated column expression inside isolated DuckDB and append to DataFrame."""
    out_col = (output_column or "").strip()
    if not out_col or not _SAFE_IDENT_RE.match(out_col):
        raise ValueError(f"Output column name '{out_col}' must match [A-Za-z_][A-Za-z0-9_]*")

    safe_expr = validate_safe_expression(expr_sql, allowed_columns=set(df.columns))
    other_cols = [c for c in df.columns if c != out_col]
    proj = ", ".join([_quote_ident(c) for c in other_cols] + [f"({safe_expr}) AS {_quote_ident(out_col)}"])
    sql = f"SELECT {proj} FROM df_tbl"

    with duckdb.connect() as con:
        _apply_duckdb_sandbox(con)
        con.register("df_tbl", df)
        return _run_duckdb_polars(con, sql)
