"""
AutoSage Core Engine — PowerBI-Grade Analytics & Join Service
Uses DuckDB + Polars with strict schema-allowlisted identifiers for zero-injection BI queries and multi-table joins.
"""

from typing import Any, Dict, List, Optional
import duckdb
import polars as pl


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _build_where_clause(
    filters: List[Dict[str, Any]],
    col_types: Dict[str, pl.DataType],
) -> tuple[str, List[Any]]:
    if not filters:
        return "", []

    clauses: List[str] = []
    params: List[Any] = []

    for f in filters:
        col = f.get("column", "")
        if col not in col_types:
            raise ValueError(f"Unknown filter column: '{col}'")
        qcol = _quote_ident(col)
        op = f.get("op")
        val = f.get("value")
        dtype = col_types[col]
        is_num = bool(dtype.is_numeric()) if hasattr(dtype, "is_numeric") else dtype in {
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
            pl.Float32, pl.Float64,
        }

        if op == "eq":
            if val is None:
                clauses.append(f"{qcol} IS NULL")
            else:
                clauses.append(f"CAST({qcol} AS VARCHAR) = ?")
                params.append(str(val))
        elif op == "in":
            vals = val if isinstance(val, list) else [val]
            include_null = None in vals
            vals = [v for v in vals if v is not None]
            if not vals:
                if include_null:
                    clauses.append(f"{qcol} IS NULL")
                continue
            placeholders = ", ".join(["?"] * len(vals))
            match = f"CAST({qcol} AS VARCHAR) IN ({placeholders})"
            clauses.append(f"({match} OR {qcol} IS NULL)" if include_null else match)
            params.extend([str(v) for v in vals])
        elif op == "range":
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                raise ValueError(f"Range filter on '{col}' requires [min, max]")
            lo, hi = val[0], val[1]
            expr_col = f"TRY_CAST({qcol} AS DOUBLE)" if is_num else qcol
            if lo is not None:
                clauses.append(f"{expr_col} >= ?")
                params.append(float(lo) if is_num else lo)
            if hi is not None:
                clauses.append(f"{expr_col} <= ?")
                params.append(float(hi) if is_num else hi)
        elif op == "gte":
            expr_col = f"TRY_CAST({qcol} AS DOUBLE)" if is_num else qcol
            clauses.append(f"{expr_col} >= ?")
            params.append(float(val) if is_num else val)
        elif op == "lte":
            expr_col = f"TRY_CAST({qcol} AS DOUBLE)" if is_num else qcol
            clauses.append(f"{expr_col} <= ?")
            params.append(float(val) if is_num else val)
        else:
            raise ValueError(f"Unsupported filter operator: '{op}'")

    if not clauses:
        return "", []
    return "WHERE " + " AND ".join(clauses), params


def _coerce_value(v: Any) -> Any:
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and (v != v):  # NaN check
        return None
    return v


def execute_bi_query(df: pl.DataFrame, query: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute an interactive PowerBI-style group-by + aggregation query against a Polars DataFrame using DuckDB.
    """
    schema = df.schema
    col_set = set(df.columns)
    group_by: List[str] = query.get("group_by") or []
    aggregations: List[Dict[str, Any]] = query.get("aggregations") or []
    filters: List[Dict[str, Any]] = query.get("filters") or []
    order_by: Optional[str] = query.get("order_by")
    order_dir: str = "ASC" if str(query.get("order_dir", "desc")).lower() == "asc" else "DESC"
    limit: int = max(1, min(int(query.get("limit") or 50), 500))

    for col in group_by:
        if col not in col_set:
            raise ValueError(f"Unknown group_by column: '{col}'")

    select_parts: List[str] = []
    out_aliases: List[str] = []
    for col in group_by:
        q = _quote_ident(col)
        group_value = f"CAST({q} AS VARCHAR)"
        if not query.get("preserve_null_groups"):
            group_value = f"COALESCE({group_value}, '(null)')"
        select_parts.append(f"{group_value} AS {q}")
        out_aliases.append(col)

    allowed_funcs = {"count", "sum", "avg", "min", "max"}
    for agg in aggregations:
        func = str(agg.get("func", "count")).lower()
        col = agg.get("column", "")
        if func not in allowed_funcs:
            raise ValueError(f"Unsupported aggregation function: '{func}'")
        if col != "*" and col not in col_set:
            raise ValueError(f"Unknown aggregation column: '{col}'")
        alias = (agg.get("alias") or f"{func}_{col if col != '*' else 'rows'}").strip()
        qalias = _quote_ident(alias)
        if func == "count":
            expr = "COUNT(*)" if col == "*" else f"COUNT({_quote_ident(col)})"
        else:
            qcol = _quote_ident(col)
            expr = f"{func.upper()}(TRY_CAST({qcol} AS DOUBLE))"
        select_parts.append(f"{expr} AS {qalias}")
        out_aliases.append(alias)

    if not select_parts:
        # Default KPI row count when caller omits both group_by and aggregations
        select_parts = ['COUNT(*) AS "count_rows"']
        out_aliases = ["count_rows"]

    where_sql, params = _build_where_clause(filters, schema)
    group_sql = f"GROUP BY {', '.join(_quote_ident(c) for c in group_by)}" if group_by else ""

    if order_by and order_by in group_by:
        # Order source values before LIMIT so numeric and temporal groups keep their native order.
        source_col = f"data_tbl.{_quote_ident(order_by)}"
        if query.get("order_as_datetime") and schema[order_by] == pl.String:
            order_sql = f"ORDER BY TRY_CAST({source_col} AS TIMESTAMPTZ) {order_dir} NULLS LAST, {source_col} {order_dir} NULLS LAST"
        else:
            order_sql = f"ORDER BY {source_col} {order_dir} NULLS LAST"
    elif order_by and order_by in out_aliases:
        order_sql = f"ORDER BY {_quote_ident(order_by)} {order_dir}"
    elif len(out_aliases) > len(group_by):
        order_sql = f"ORDER BY {_quote_ident(out_aliases[len(group_by)])} {order_dir}"
    elif out_aliases:
        order_sql = f"ORDER BY {_quote_ident(out_aliases[0])} ASC"
    else:
        order_sql = ""

    sql = f"SELECT {', '.join(select_parts)} FROM data_tbl {where_sql} {group_sql} {order_sql} LIMIT {limit}"
    count_sql = f"SELECT COUNT(*) FROM data_tbl {where_sql}"

    with duckdb.connect() as con:
        con.register("data_tbl", df)
        filtered_total = int(con.execute(count_sql, params).fetchone()[0])
        rel = con.execute(sql, params)
        col_names = [desc[0] for desc in rel.description]
        raw_rows = rel.fetchall()

    rows = [
        {col_names[i]: _coerce_value(row[i]) for i in range(len(col_names))}
        for row in raw_rows
    ]
    return {
        "columns": col_names,
        "rows": rows,
        "totalRows": int(df.height),
        "filteredRows": filtered_total,
    }


def join_dataframes(
    left_df: pl.DataFrame,
    right_df: pl.DataFrame,
    left_key: str,
    right_key: str,
    join_type: str = "inner",
) -> pl.DataFrame:
    """Safely join two Polars DataFrames using explicit key columns and compatible string/numeric keys."""
    if left_key not in left_df.columns:
        raise ValueError(f"Left join key '{left_key}' not found in left dataset")
    if right_key not in right_df.columns:
        raise ValueError(f"Right join key '{right_key}' not found in right dataset")

    how_map = {"inner": "inner", "left": "left", "right": "right", "outer": "full"}
    how = how_map.get(join_type.lower())
    if not how:
        raise ValueError(f"Unsupported join_type: '{join_type}'")

    l_df = left_df
    r_df = right_df
    if l_df.schema[left_key] != r_df.schema[right_key]:
        # Coerce mismatched key dtypes to Utf8 safely so heterogeneous joins succeed
        l_df = l_df.with_columns(pl.col(left_key).cast(pl.Utf8))
        r_df = r_df.with_columns(pl.col(right_key).cast(pl.Utf8))

    return l_df.join(
        r_df,
        left_on=left_key,
        right_on=right_key,
        how=how,  # type: ignore[arg-type]
        suffix="_right",
        coalesce=True,
    )
