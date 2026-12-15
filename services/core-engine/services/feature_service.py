"""
AutoSage Core Engine — Feature Engineering Service
Executes real tabular feature transformations in Polars.
"""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl

from services.data_service import _coerce_datetime_series
from services import visual_sql_service

logger = logging.getLogger(__name__)


def apply_feature_steps(
    df: pl.DataFrame,
    steps: List[Dict[str, Any]],
) -> Tuple[pl.DataFrame, List[str]]:
    """
    Apply a list of feature engineering operations to a Polars DataFrame.
    Supports all 10 AutoSage ComposeStage operations plus safe `sql_expression`.
    """
    log: List[str] = []

    for step in steps:
        op = step.get("op", "")
        source_cols = step.get("sourceColumns") or step.get("source_columns") or []
        output_col = step.get("outputColumn") or step.get("output_column") or ""
        params = step.get("params") or {}

        if op == "sql_expression":
            expr_sql = str(params.get("expression") or "").strip()
            out_name = output_col or "custom_feature"
            df = visual_sql_service.evaluate_sql_expression_column(df, out_name, expr_sql)
            log.append(f"SQL Expression '{out_name} = {expr_sql}' evaluated cleanly")
            continue

        try:
            if not source_cols or source_cols[0] not in df.columns:
                log.append(f"Skipped '{op}': missing source column {source_cols}")
                continue

            src1 = source_cols[0]
            out_name = output_col or f"{src1}_{op}"

            if op == "bin_numeric":
                n_bins = max(2, int(params.get("n_bins", 5)))
                s = df[src1].cast(pl.Float64, strict=False)
                valid = s.drop_nulls().to_numpy()
                if len(valid) > 0:
                    lo, hi = float(np.min(valid)), float(np.max(valid))
                    if hi > lo:
                        edges = np.linspace(lo, hi, n_bins + 1)
                        raw = s.to_numpy()
                        binned = np.where(
                            np.isnan(raw),
                            None,
                            np.clip(np.digitize(raw, edges[1:-1], right=False), 0, n_bins - 1),
                        )
                        df = df.with_columns(
                            pl.Series(out_name, [int(x) if x is not None else None for x in binned], dtype=pl.Int64)
                        )
                        log.append(f"Binned '{src1}' into {n_bins} bins -> '{out_name}'")

            elif op == "one_hot_encode":
                before_cols = set(df.columns)
                df = df.to_dummies(columns=[src1])
                added = len(set(df.columns) - before_cols)
                log.append(f"One-hot encoded '{src1}' (+{max(0, added)} columns)")

            elif op == "label_encode":
                uniq = sorted([str(v) for v in df[src1].drop_nulls().unique().to_list()])
                mapping = {val: idx for idx, val in enumerate(uniq)}
                df = df.with_columns(
                    pl.col(src1).cast(pl.Utf8).replace(mapping, default=None).cast(pl.Int64, strict=False).alias(out_name)
                )
                log.append(f"Label encoded '{src1}' -> '{out_name}' ({len(mapping)} classes)")

            elif op == "extract_date_parts":
                dt_series = _coerce_datetime_series(df[src1])
                df = df.with_columns([
                    dt_series.dt.year().alias(f"{src1}_year"),
                    dt_series.dt.month().alias(f"{src1}_month"),
                    dt_series.dt.day().alias(f"{src1}_day"),
                    dt_series.dt.weekday().alias(f"{src1}_dayofweek"),
                    dt_series.dt.hour().alias(f"{src1}_hour"),
                ])
                log.append(f"Extracted date parts (year, month, day, dayofweek, hour) from '{src1}'")

            elif op == "polynomial":
                degree = max(2, min(5, int(params.get("degree", 2))))
                for d in range(2, degree + 1):
                    col_out = out_name if degree == 2 and output_col else f"{src1}_pow{d}"
                    df = df.with_columns(
                        (pl.col(src1).cast(pl.Float64, strict=False) ** d).alias(col_out)
                    )
                log.append(f"Created polynomial features up to degree {degree} for '{src1}'")

            elif op == "log_transform":
                s = pl.col(src1).cast(pl.Float64, strict=False)
                df = df.with_columns(
                    pl.when(s >= 0).then((s + 1.0).log()).otherwise(None).alias(out_name)
                )
                log.append(f"Applied log1p transform on '{src1}' -> '{out_name}'")

            elif op == "interaction":
                if len(source_cols) < 2 or source_cols[1] not in df.columns:
                    log.append("Skipped 'interaction': requires two valid source columns")
                    continue
                src2 = source_cols[1]
                df = df.with_columns(
                    (
                        pl.col(src1).cast(pl.Float64, strict=False)
                        * pl.col(src2).cast(pl.Float64, strict=False)
                    ).alias(out_name)
                )
                log.append(f"Created interaction '{src1} * {src2}' -> '{out_name}'")

            elif op == "ratio":
                if len(source_cols) < 2 or source_cols[1] not in df.columns:
                    log.append("Skipped 'ratio': requires two valid source columns")
                    continue
                src2 = source_cols[1]
                c1 = pl.col(src1).cast(pl.Float64, strict=False)
                c2 = pl.col(src2).cast(pl.Float64, strict=False)
                df = df.with_columns(
                    (c1 / pl.when(c2 != 0).then(c2).otherwise(None)).alias(out_name)
                )
                log.append(f"Created ratio '{src1} / {src2}' -> '{out_name}'")

            elif op == "difference":
                if len(source_cols) < 2 or source_cols[1] not in df.columns:
                    log.append("Skipped 'difference': requires two valid source columns")
                    continue
                src2 = source_cols[1]
                df = df.with_columns(
                    (
                        pl.col(src1).cast(pl.Float64, strict=False)
                        - pl.col(src2).cast(pl.Float64, strict=False)
                    ).alias(out_name)
                )
                log.append(f"Created difference '{src1} - {src2}' -> '{out_name}'")

            elif op == "aggregate":
                if len(source_cols) < 2 or source_cols[1] not in df.columns:
                    log.append("Skipped 'aggregate': requires group column and value column")
                    continue
                key_col, val_col = src1, source_cols[1]
                func = str(params.get("func", "mean")).lower()
                val_expr = pl.col(val_col).cast(pl.Float64, strict=False)
                agg_map = {
                    "mean": val_expr.mean(),
                    "sum": val_expr.sum(),
                    "count": val_expr.count(),
                    "min": val_expr.min(),
                    "max": val_expr.max(),
                    "std": val_expr.std(),
                }
                expr = agg_map.get(func, val_expr.mean()).over(key_col).alias(out_name)
                df = df.with_columns(expr)
                log.append(f"Computed {func}({val_col}) over '{key_col}' -> '{out_name}'")

            else:
                log.append(f"Unsupported feature op: '{op}'")

        except Exception as e:
            log.append(f"Error in feature step '{op}' on {source_cols}: {str(e)}")
            logger.warning(f"Feature step failed: {op} / {source_cols} — {e}")

    return df, log
