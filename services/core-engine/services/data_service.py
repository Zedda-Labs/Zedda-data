"""
AutoSage Core Engine — Data Service
Handles dataset ingestion (CSV, Excel, Parquet, JSON) using DuckDB for sub-second profiling
and Polars for fast multi-threaded data transformations.

This service completely replaces the browser-side Pyodide WASM engine.
"""

import io
import json
import os
import re
import uuid
import tempfile
import logging
import math
from datetime import datetime, date as dt_date
from typing import Optional, List, Dict, Any, Tuple

import duckdb
import polars as pl
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ============================================================
# FORMAT LOADERS — DuckDB reads all formats natively
# ============================================================

SUPPORTED_FORMATS = {
    "csv": ["text/csv", "application/csv"],
    "excel": [
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel",
    ],
    "parquet": ["application/octet-stream", "application/parquet"],
    "json": ["application/json", "text/json"],
}


_ALLOWED_UPLOAD_SUFFIXES = frozenset({".csv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl"})

DATASET_STAGE_RAW = "raw"
DATASET_STAGE_CLEAN = "clean"
DATASET_STAGE_FEATURES = "features"
DATASET_STAGE_JOINED = "joined"
VALID_DATASET_STAGES = frozenset({
    DATASET_STAGE_RAW,
    DATASET_STAGE_CLEAN,
    DATASET_STAGE_FEATURES,
    DATASET_STAGE_JOINED,
    "vision",
})
_LEGACY_STAGE_ALIASES = {
    "cleaned": DATASET_STAGE_CLEAN,
    "engineered": DATASET_STAGE_FEATURES,
}


def normalize_dataset_stage(stage: Optional[str]) -> str:
    """Normalize canonical and legacy dataset stage identifiers cleanly."""
    clean = (stage or DATASET_STAGE_RAW).strip().lower()
    if not clean:
        return DATASET_STAGE_RAW
    return _LEGACY_STAGE_ALIASES.get(clean, clean)


def _safe_temp_suffix(filename: str, fmt: str) -> str:
    raw_ext = f".{filename.rsplit('.', 1)[-1].lower()}" if "." in (filename or "") else ""
    if raw_ext in _ALLOWED_UPLOAD_SUFFIXES:
        return raw_ext
    fmt_default = {
        "csv": ".csv",
        "excel": ".xlsx",
        "parquet": ".parquet",
        "json": ".json",
    }.get(fmt)
    if fmt_default:
        return fmt_default
    raise ValueError(f"Unsupported upload suffix: {raw_ext or 'none'}")


def detect_format(filename: str, content_type: str = "") -> str:
    """Detect file format from extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    fmt_map = {
        "csv": "csv",
        "xlsx": "excel",
        "xls": "excel",
        "parquet": "parquet",
        "json": "json",
        "jsonl": "json",
    }
    return fmt_map.get(ext, "csv")


def _excel_cell_to_raw(cell: Any) -> Any:
    """Extract Excel cell value without stripping fixed-width zero-padded numeric formats."""
    val = cell.value
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat(sep=" ")
    if isinstance(val, dt_date):
        return val.isoformat()
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        fmt = str(getattr(cell, "number_format", "") or "").strip()
        if fmt and re.fullmatch(r"0+", fmt) and val >= 0:
            return str(val).zfill(len(fmt))
        return val
    return val

def _records_to_safe_polars(columns: List[str], col_values: Dict[str, List[Any]]) -> pl.DataFrame:
    """Build a Polars DataFrame preserving raw strings whenever a column has mixed scalar types or leading-zero text."""
    series_list: List[pl.Series] = []
    for col in columns:
        vals = col_values.get(col, [])
        non_null = [v for v in vals if v is not None]
        if not non_null:
            series_list.append(pl.Series(col, vals, dtype=pl.String))
            continue

        # Treat bool separately from int (isinstance(True, int) is True in Python)
        kinds = {
            "bool" if isinstance(v, bool)
            else "int" if isinstance(v, int)
            else "float" if isinstance(v, float)
            else "str"
            for v in non_null
        }
        has_leading_zero_str = any(isinstance(v, str) and _is_leading_zero_code(v.strip()) for v in non_null)

        if len(kinds) == 1 and not has_leading_zero_str:
            kind = next(iter(kinds))
            if kind == "bool":
                series_list.append(pl.Series(col, vals, dtype=pl.Boolean))
            elif kind == "int":
                series_list.append(pl.Series(col, vals, dtype=pl.Int64))
            elif kind == "float":
                series_list.append(pl.Series(col, [float(v) if v is not None else None for v in vals], dtype=pl.Float64))
            else:
                series_list.append(pl.Series(col, [str(v) if v is not None else None for v in vals], dtype=pl.String))
        elif kinds <= {"int", "float"} and not has_leading_zero_str:
            series_list.append(pl.Series(col, [float(v) if v is not None else None for v in vals], dtype=pl.Float64))
        else:
            # Mixed scalar types (e.g. ints + 'abc', dates + '05/01/2026', or leading-zero codes): preserve text safely
            str_vals = [
                None if v is None else (json.dumps(v) if isinstance(v, (dict, list)) else str(v))
                for v in vals
            ]
            series_list.append(pl.Series(col, str_vals, dtype=pl.String))

    return pl.DataFrame(series_list)


def _load_json_to_polars_path(tmp_path: str, *, is_jsonl: bool) -> pl.DataFrame:
    if is_jsonl:
        records = []
        with open(tmp_path, "r", encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
    else:
        with open(tmp_path, "r", encoding="utf-8-sig", errors="replace") as fh:
            parsed = json.load(fh)
        if isinstance(parsed, list):
            records = parsed
        elif isinstance(parsed, dict):
            # Columnar dict {"a": [...], "b": [...]}
            if parsed and all(isinstance(v, list) for v in parsed.values()):
                cols = list(parsed.keys())
                return _records_to_safe_polars(cols, {c: list(parsed[c]) for c in cols})
            records = [parsed]
        else:
            raise ValueError("JSON dataset must be an array of objects or a columnar object")

    if not records:
        return pl.DataFrame()
    if not all(isinstance(r, dict) for r in records):
        raise ValueError("JSON records must be objects")

    columns: List[str] = []
    seen_cols = set()
    for rec in records:
        for k in rec.keys():
            ks = str(k)
            if ks not in seen_cols:
                seen_cols.add(ks)
                columns.append(ks)
    col_values = {c: [rec.get(c) for rec in records] for c in columns}
    return _records_to_safe_polars(columns, col_values)


def _load_json_to_polars(raw_bytes: bytes, *, is_jsonl: bool) -> pl.DataFrame:
    with tempfile.NamedTemporaryFile(suffix=".jsonl" if is_jsonl else ".json", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    try:
        return _load_json_to_polars_path(tmp_path, is_jsonl=is_jsonl)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _load_excel_to_polars(tmp_path: str, ext: str) -> pl.DataFrame:
    if ext == "xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(tmp_path, read_only=True, data_only=True)
        try:
            ws = wb.active
            rows_iter = ws.iter_rows(values_only=False)
            header_cells = next(rows_iter, None)
            if header_cells is None:
                return pl.DataFrame()
            columns = [
                (str(c.value).strip() if c.value is not None and str(c.value).strip() else f"column_{idx + 1}")
                for idx, c in enumerate(header_cells)
            ]
            col_values: Dict[str, List[Any]] = {c: [] for c in columns}
            # Deduplicate raw Excel header collisions before building Polars columns cleanly
            if len(set(columns)) != len(columns):
                seen_h: Dict[str, int] = {}
                uniq_cols: List[str] = []
                for c in columns:
                    cnt = seen_h.get(c, 0) + 1
                    seen_h[c] = cnt
                    uniq_cols.append(c if cnt == 1 else f"{c}_{cnt}")
                columns = uniq_cols
                col_values = {c: [] for c in columns}

            n_cols = len(columns)
            for row_cells in rows_iter:
                for idx in range(n_cols):
                    val = _excel_cell_to_raw(row_cells[idx]) if idx < len(row_cells) else None
                    col_values[columns[idx]].append(val)
            return _records_to_safe_polars(columns, col_values)
        finally:
            wb.close()
    return pl.read_excel(tmp_path, engine="openpyxl")


def _normalize_dataframe_columns(df: pl.DataFrame) -> pl.DataFrame:
    seen: Dict[str, int] = {}
    new_names: List[str] = []
    for col in df.columns:
        base = re.sub(r"\s+", "_", str(col).strip()) or "column"
        count = seen.get(base, 0) + 1
        seen[base] = count
        unique_name = base if count == 1 else f"{base}_{count}"
        new_names.append(unique_name)
    df.columns = new_names
    return df


def load_to_polars_from_path(file_path: str | os.PathLike[str], filename: str) -> pl.DataFrame:
    """
    Load a dataset file on disk into a Polars DataFrame without guessing CSV schemas
    or duplicating raw file bytes in Python memory.
    """
    fmt = detect_format(filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "csv"
    path_str = os.fspath(file_path)

    if fmt == "csv":
        try:
            df = pl.read_csv(path_str, infer_schema=False)
        except UnicodeDecodeError:
            df = pl.read_csv(path_str, infer_schema=False, encoding="utf8-lossy")
        except pl.exceptions.ComputeError as exc:
            if "utf-8" not in str(exc).lower() and "utf8" not in str(exc).lower():
                raise
            df = pl.read_csv(path_str, infer_schema=False, encoding="utf8-lossy")
    elif fmt == "excel":
        df = _load_excel_to_polars(path_str, ext)
    elif fmt == "parquet":
        df = pl.read_parquet(path_str)
    elif fmt == "json":
        df = _load_json_to_polars_path(path_str, is_jsonl=(ext == "jsonl"))
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    return _normalize_dataframe_columns(df)


def load_to_polars(file_bytes: bytes, filename: str) -> pl.DataFrame:
    """
    Load file bytes into a Polars DataFrame without guessing CSV schemas.
    Supports CSV, Excel, Parquet, JSON, and JSONL with strict temp suffix allowlisting.
    """
    fmt = detect_format(filename)
    safe_suffix = _safe_temp_suffix(filename, fmt)

    with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        return load_to_polars_from_path(tmp_path, filename)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ============================================================
# DATA PROFILING — DuckDB SQL aggregations
# ============================================================

def profile_dataframe(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Compute a complete DatasetProfile from a Polars DataFrame.
    Returns a JSON-serializable dictionary matching the AutoSage ProfileResponse schema.
    """
    n_rows, n_cols = df.shape
    columns_profile = []

    numeric_dtypes = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        pl.Float32, pl.Float64,
    )

    for col in df.columns:
        col_data = df[col]
        dtype = str(col_data.dtype)
        null_count = col_data.null_count()
        null_pct = null_count / n_rows if n_rows > 0 else 0.0
        non_null = n_rows - null_count
        unique_count = col_data.n_unique()
        unique_pct = unique_count / n_rows if n_rows > 0 else 0.0
        is_constant = unique_count <= 1
        is_high_card = n_rows > 0 and unique_count > min(0.9 * n_rows, 10000)
        is_low_card = unique_count <= 20 and not is_constant

        inferred_type = _infer_column_type(col_data, dtype, unique_count, n_rows)
        is_float = col_data.dtype in (pl.Float32, pl.Float64)
        name_lower = col.lower()
        looks_like_id = name_lower == "id" or name_lower.endswith("_id") or "uuid" in name_lower
        is_primary_key = bool(
            null_count == 0
            and unique_count == n_rows
            and not is_float
            and ((looks_like_id and n_rows >= 5) or (n_rows >= 20 and is_high_card))
        )

        col_profile: Dict[str, Any] = {
            "name": col,
            "dtype": dtype,
            "type": inferred_type,
            "role": "feature",
            "nonNull": int(non_null),
            "nullCount": int(null_count),
            "nullPct": round(null_pct, 4),
            "uniqueCount": int(unique_count),
            "uniquePct": round(unique_pct, 4),
            "isConstant": bool(is_constant),
            "isHighCardinality": bool(is_high_card),
            "isLowCardinality": bool(is_low_card),
            "isPrimaryKey": is_primary_key,
            "isForeignKeyCandidate": False,
            "memoryBytes": col_data.estimated_size(),
            "issues": [],
            "sample": _safe_sample(col_data),
        }

        # Numeric stats & real 20-bin histogram
        if col_data.dtype in numeric_dtypes:
            valid = col_data.drop_nulls()
            if len(valid) > 0:
                min_v = _safe_float(valid.min())
                max_v = _safe_float(valid.max())
                col_profile.update({
                    "min": min_v,
                    "max": max_v,
                    "mean": _safe_float(valid.mean()),
                    "median": _safe_float(valid.median()),
                    "std": _safe_float(valid.std()),
                    "q25": _safe_float(valid.quantile(0.25)),
                    "q75": _safe_float(valid.quantile(0.75)),
                })
                try:
                    arr = valid.to_numpy().astype(float)
                    arr = arr[np.isfinite(arr)]
                    if len(arr) > 0:
                        if float(np.min(arr)) == float(np.max(arr)):
                            col_profile["histogram"] = {
                                "bins": [round(float(arr[0]), 4)],
                                "counts": [int(len(arr))],
                            }
                        else:
                            n_bins = min(20, max(2, int(unique_count)))
                            counts, edges = np.histogram(arr, bins=n_bins)
                            col_profile["histogram"] = {
                                "bins": [round(float(b), 4) for b in edges[:-1]],
                                "edges": [round(float(b), 4) for b in edges],
                                "counts": [int(c) for c in counts],
                            }
                except Exception:
                    pass

        # Categorical/low-cardinality value counts (independently of numeric branch!)
        if inferred_type in ("categorical", "boolean", "text") or unique_count <= 25:
            try:
                counts = (
                    df.select(pl.col(col))
                    .drop_nulls()
                    .group_by(col)
                    .agg(pl.len().alias("count"))
                    .sort("count", descending=True)
                    .head(15)
                )
                top_vals = [
                    {"value": str(r[col]), "count": int(r["count"])}
                    for r in counts.iter_rows(named=True)
                ]
                if top_vals:
                    col_profile["topValues"] = top_vals
                    col_profile["valueCounts"] = {v["value"]: v["count"] for v in top_vals}
            except Exception:
                pass

        # Datetime bounds
        if inferred_type == "datetime":
            col_profile["role"] = "datetime"
            try:
                parsed_dt = _coerce_datetime_series(col_data).drop_nulls()
                if len(parsed_dt) > 0:
                    col_profile["minDate"] = str(parsed_dt.min())
                    col_profile["maxDate"] = str(parsed_dt.max())
            except Exception:
                pass

        # Detected issues
        if null_pct > 0.3:
            col_profile["issues"].append(f"High missing rate: {null_pct:.1%}")
        if is_constant:
            col_profile["issues"].append("Constant column — no variance")
        if col_profile.get("isPrimaryKey"):
            col_profile["role"] = "id"
            col_profile["issues"].append("Potential ID/primary key — should be excluded from training")

        columns_profile.append(col_profile)

    # Duplicate columns detection using vectorized Polars hashing + exact series verification (no .to_list() copies)
    duplicate_col_count = 0
    if n_cols > 1:
        hash_buckets: Dict[Tuple[str, int, int, int], List[pl.Series]] = {}
        for col in df.columns:
            series = df[col]
            try:
                hashed = series.hash(seed=42)
                h_sum = int(hashed.sum() or 0)
                h_max = int(hashed.max() or 0)
            except Exception:
                h_sum = hash(tuple(series.to_list()))
                h_max = 0
            sig_key = (str(series.dtype), int(series.null_count()), h_sum, h_max)
            candidates = hash_buckets.get(sig_key)
            if candidates is None:
                hash_buckets[sig_key] = [series]
            elif any(series.equals(existing) for existing in candidates):
                duplicate_col_count += 1
            else:
                candidates.append(series)

    # Overall stats
    total_cells = n_rows * n_cols
    total_nulls = sum(c["nullCount"] for c in columns_profile)
    completeness = 1.0 - (total_nulls / total_cells) if total_cells > 0 else 1.0
    quality_score = _compute_quality_score(df, columns_profile, completeness)

    # Correlations (numeric columns only, pairwise without fake 0 fill)
    correlations = _compute_correlations(df, max_cols=20)
    suggestions = suggest_type_conversions(df)

    # Mark leading-zero identifiers cleanly on column profile issues without auto-converting
    for c_prof in columns_profile:
        col_s = df[c_prof["name"]]
        if col_s.dtype in (pl.Utf8, pl.String):
            non_null_strs = [str(v).strip() for v in col_s.drop_nulls().to_list()]
            if any(_is_leading_zero_code(v) for v in non_null_strs):
                c_prof["issues"].append("Leading zeros detected — preserved as text identifier")

    # Detect target column and problem type
    target_col, problem_type = _detect_target(columns_profile, df)

    return {
        "rowCount": int(n_rows),
        "colCount": int(n_cols),
        "memoryBytes": int(df.estimated_size()),
        "duplicateRowCount": int(df.is_duplicated().sum()),
        "duplicateColumnCount": int(duplicate_col_count),
        "totalNullCells": int(total_nulls),
        "totalCells": int(total_cells),
        "overallCompleteness": round(completeness, 4),
        "qualityScore": round(quality_score, 1),
        "columns": columns_profile,
        "suggestedTypeConversions": suggestions,
        "detectedTargetColumn": target_col,
        "detectedProblemType": problem_type,
        "detectedPrimaryKey": next(
            (c["name"] for c in columns_profile if c.get("isPrimaryKey")), None
        ),
        "detectedDateTimeColumns": [
            c["name"] for c in columns_profile if c["type"] == "datetime"
        ],
        "correlations": correlations,
    }


# ============================================================
# DATA CLEANING — Polars operations
# ============================================================

def apply_cleaning_steps(
    df: pl.DataFrame, steps: List[Dict[str, Any]]
) -> Tuple[pl.DataFrame, List[str]]:
    """
    Apply a list of cleaning operations to a Polars DataFrame.
    Returns the cleaned DataFrame and an audit log.
    """
    log: List[str] = []

    for step in steps:
        step_type = step.get("type", "")
        col = step.get("column")
        params = step.get("params", {})

        try:
            if step_type == "drop_column":
                if col and col in df.columns:
                    df = df.drop(col)
                    log.append(f"Dropped column: {col}")

            elif step_type == "drop_row":
                if col and col in df.columns:
                    before = len(df)
                    condition = params.get("condition", "isnull")
                    target_val = params.get("value")
                    if condition == "isnull" or target_val is None:
                        df = df.filter(pl.col(col).is_not_null())
                    elif condition == "eq":
                        df = df.filter(pl.col(col) != target_val)
                    elif condition == "neq":
                        df = df.filter(pl.col(col) == target_val)
                    elif condition == "gt":
                        df = df.filter(pl.col(col) <= target_val)
                    elif condition == "lt":
                        df = df.filter(pl.col(col) >= target_val)
                    log.append(f"Dropped {before - len(df)} rows matching rule on '{col}'")

            elif step_type == "fill_missing":
                strategy = params.get("strategy", "mean")
                value = params.get("value")
                if col and col in df.columns:
                    series = df[col]
                    numeric_types = (
                        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                        pl.Float32, pl.Float64,
                    )
                    if strategy == "ffill":
                        df = df.with_columns(pl.col(col).forward_fill().alias(col))
                    elif strategy == "bfill":
                        df = df.with_columns(pl.col(col).backward_fill().alias(col))
                    else:
                        if strategy == "mean" and series.dtype in numeric_types:
                            fill_val = series.mean()
                        elif strategy == "median" and series.dtype in numeric_types:
                            fill_val = series.median()
                        elif strategy == "mode":
                            mode_vals = series.drop_nulls().mode()
                            fill_val = mode_vals[0] if len(mode_vals) > 0 else None
                        elif strategy == "constant":
                            fill_val = value
                            if fill_val is None:
                                fill_val = 0 if series.dtype in numeric_types else "missing"
                        else:
                            fill_val = series.mean() if series.dtype in numeric_types else None

                        if fill_val is not None:
                            df = df.with_columns(df[col].fill_null(pl.lit(fill_val).cast(series.dtype, strict=False)).alias(col))
                    log.append(f"Filled missing in '{col}' with strategy: {strategy}")

            elif step_type == "drop_missing":
                if col and col in df.columns:
                    threshold = params.get("threshold")
                    if threshold is not None:
                        null_pct = df[col].null_count() / len(df) if len(df) > 0 else 0
                        if null_pct > threshold:
                            df = df.drop(col)
                            log.append(f"Dropped column '{col}' ({null_pct:.1%} missing > {threshold:.0%} threshold)")
                    else:
                        before = len(df)
                        df = df.filter(pl.col(col).is_not_null())
                        log.append(f"Dropped {before - len(df)} rows with missing '{col}'")
                else:
                    before = len(df)
                    df = df.drop_nulls()
                    log.append(f"Dropped {before - len(df)} rows with any missing values")

            elif step_type == "remove_duplicates":
                before = len(df)
                df = df.unique(maintain_order=True)
                log.append(f"Removed {before - len(df)} duplicate rows")

            elif step_type == "convert_type":
                new_type = str(params.get("new_type", "float")).lower()
                date_format = params.get("date_format")
                dayfirst = params.get("dayfirst")
                on_error = str(params.get("on_error", "fail")).lower()
                if col and col in df.columns:
                    converted = _convert_column_strict(
                        df[col],
                        new_type,
                        date_format=date_format,
                        dayfirst=dayfirst,
                        on_error=on_error,
                    )
                    df = df.with_columns(converted.alias(col))
                    log.append(f"Converted '{col}' to {new_type}")

            elif step_type == "parse_datetime":
                date_format = params.get("date_format")
                dayfirst = params.get("dayfirst")
                on_error = str(params.get("on_error", "fail")).lower()
                if col and col in df.columns:
                    parsed = _convert_column_strict(
                        df[col],
                        "datetime",
                        date_format=date_format,
                        dayfirst=dayfirst,
                        on_error=on_error,
                    )
                    df = df.with_columns(parsed.alias(col))
                    log.append(f"Parsed '{col}' as datetime")

            elif step_type == "encode_categorical":
                method = params.get("method", "label")
                if col and col in df.columns:
                    if method == "one_hot":
                        df = df.to_dummies(columns=[col])
                        log.append(f"One-hot encoded '{col}'")
                    else:
                        uniq = sorted([str(v) for v in df[col].drop_nulls().unique().to_list()])
                        mapping = {val: idx for idx, val in enumerate(uniq)}
                        df = df.with_columns(
                            pl.col(col).cast(pl.Utf8).replace(mapping, default=None).cast(pl.Int64, strict=False).alias(col)
                        )
                        log.append(f"Label encoded '{col}' ({len(mapping)} categories)")

            elif step_type == "scale_numeric":
                method = params.get("method", "standard")
                if col and col in df.columns:
                    s = df[col].cast(pl.Float64, strict=False)
                    if method == "minmax":
                        mn, mx = s.min(), s.max()
                        if mn is not None and mx is not None and mx > mn:
                            df = df.with_columns(((s - mn) / (mx - mn)).alias(col))
                            log.append(f"Min-Max scaled '{col}'")
                    else:
                        mu, sigma = s.mean(), s.std()
                        if sigma is not None and sigma > 0:
                            df = df.with_columns(((s - mu) / sigma).alias(col))
                            log.append(f"Standardized '{col}'")

            elif step_type == "clip_outliers":
                method = params.get("method", "iqr")
                if col and col in df.columns:
                    series = df[col]
                    if series.dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64):
                        if method == "iqr":
                            q25 = series.quantile(0.25)
                            q75 = series.quantile(0.75)
                            if q25 is not None and q75 is not None:
                                iqr = q75 - q25
                                low, high = q25 - 1.5 * iqr, q75 + 1.5 * iqr
                                df = df.with_columns(df[col].clip(low, high).alias(col))
                                log.append(f"Clipped outliers in '{col}' using IQR method")
                        elif method == "zscore":
                            mean = series.mean()
                            std = series.std()
                            if std and std > 0 and mean is not None:
                                low = mean - 3 * std
                                high = mean + 3 * std
                                df = df.with_columns(df[col].clip(low, high).alias(col))
                            log.append(f"Clipped outliers in '{col}' using Z-score method")

            elif step_type == "normalize_text":
                if col and col in df.columns and df[col].dtype == pl.Utf8:
                    df = df.with_columns(
                        pl.col(col).str.strip_chars().str.to_lowercase().alias(col)
                    )
                    log.append(f"Normalized text in '{col}'")

            elif step_type == "fix_invalid":
                invalid_values = params.get("invalid_values", ["", "NA", "N/A", "null", "NULL", "None", "?", "nan"])
                if col and col in df.columns:
                    df = df.with_columns(
                        pl.when(pl.col(col).cast(pl.Utf8).is_in(invalid_values))
                        .then(None)
                        .otherwise(pl.col(col))
                        .alias(col)
                    )
                    log.append(f"Replaced invalid values in '{col}' with null")

        except ValueError:
            raise
        except Exception as e:
            log.append(f"Error in step '{step_type}' on '{col}': {str(e)}")
            logger.warning(f"Cleaning step failed: {step_type} / {col} — {e}")

    return df, log


def generate_auto_cleaning_steps(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Generate a recommended list of cleaning steps from a dataset profile.
    This powers the Cortex 'APPLY' one-click auto-clean.
    """
    steps: List[Dict[str, Any]] = []

    for col in profile.get("columns", []):
        name = col["name"]

        # Suggest dropping constant columns — NEVER preselected without explicit approval
        if col.get("isConstant"):
            steps.append({
                "type": "drop_column",
                "column": name,
                "params": {},
                "preselected": False,
                "reason": "Constant column has no variance",
            })
            continue

        # Suggest dropping columns with >80% missing — NEVER preselected without explicit approval
        if col.get("nullPct", 0) > 0.8:
            steps.append({
                "type": "drop_column",
                "column": name,
                "params": {},
                "preselected": False,
                "reason": f"{col['nullPct']:.1%} missing — too high to impute",
            })
            continue

        # Fill missing values for numeric columns
        if col.get("nullPct", 0) > 0 and col.get("type") in ("integer", "float"):
            strategy = "median" if col.get("nullPct", 0) < 0.3 else "mean"
            steps.append({
                "type": "fill_missing",
                "column": name,
                "params": {"strategy": strategy},
                "preselected": True,
                "reason": f"Fill {col['nullPct']:.1%} missing values",
            })

        # Fill missing values for categorical columns
        if col.get("nullPct", 0) > 0 and col.get("type") == "categorical":
            steps.append({
                "type": "fill_missing",
                "column": name,
                "params": {"strategy": "mode"},
                "preselected": True,
                "reason": "Fill categorical missing with mode",
            })

    # Always suggest remove_duplicates if any exist
    if profile.get("duplicateRowCount", 0) > 0:
        steps.append({
            "type": "remove_duplicates",
            "column": None,
            "params": {},
            "preselected": True,
            "reason": f"Remove {profile['duplicateRowCount']} duplicate rows",
        })

    return steps


# ============================================================
# DATA PREVIEW
# ============================================================

def get_preview(df: pl.DataFrame, max_rows: int = 50) -> Dict[str, Any]:
    """Return a JSON-serializable preview of a DataFrame."""
    sample = df.head(max_rows)
    rows = []
    for row in sample.iter_rows(named=True):
        safe_row = {k: _json_safe(v) for k, v in row.items()}
        rows.append(safe_row)
    return {
        "columns": df.columns,
        "rows": rows,
        "total_rows": len(df),
    }


def compute_time_series(
    df: pl.DataFrame,
    date_column: str,
    value_column: str,
    max_points: int = 300,
) -> Dict[str, Any]:
    """Compute a chronologically sorted real time series from the full DataFrame."""
    if date_column not in df.columns or value_column not in df.columns:
        raise ValueError(f"Columns '{date_column}' or '{value_column}' not found in dataset")

    dt_series = _coerce_datetime_series(df[date_column])
    val_series = df[value_column].cast(pl.Float64, strict=False)
    ts_df = pl.DataFrame({"_dt": dt_series, "_val": val_series}).drop_nulls().sort("_dt")

    if len(ts_df) == 0:
        return {"dates": [], "values": []}

    # Aggregate duplicates on identical timestamps with mean, keeping chronological order
    agg_df = ts_df.group_by("_dt", maintain_order=True).agg(pl.col("_val").mean().alias("_val")).sort("_dt")
    if len(agg_df) > max_points:
        step = max(1, len(agg_df) // max_points)
        agg_df = agg_df.gather_every(step)

    return {
        "dates": [str(d) for d in agg_df["_dt"].to_list()],
        "values": [_safe_float(v) for v in agg_df["_val"].to_list()],
    }


# ============================================================
# HELPERS & STRICT TYPE CONVERSION SUGGESTIONS (F1-F3)
# ============================================================

_INT_TEXT_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$")
_SLASH_OR_DASH_DATE_RE = re.compile(r"^(\d{1,2})([/-])(\d{1,2})\2(\d{4})$")


def _is_leading_zero_code(val: str) -> bool:
    """Return True for digit strings with leading zeros (e.g. '00123', '09876543210')."""
    s = (val or "").strip()
    return len(s) > 1 and s[0] == "0" and s.isdigit()


def _parse_int_strict_val(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid integer value: {raw!r}")
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if not _INT_TEXT_RE.fullmatch(s):
        raise ValueError(f"Invalid integer value: {raw!r}")
    return int(s)


def _parse_float_strict_val(raw: Any) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid float value: {raw!r}")
    if isinstance(raw, (int, float)):
        f = float(raw)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float value: {raw!r}")
        return f
    s = str(raw).strip()
    if not s:
        raise ValueError("Empty string is not a valid float")
    try:
        f = float(s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float value: {raw!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float value: {raw!r}")
    return f


def _parse_bool_strict_val(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _classify_date_tokens(values: List[str]) -> Dict[str, Any]:
    """Inspect string values as dates without ever guessing ambiguous DD/MM vs MM/DD."""
    iso_date = 0
    iso_dt = 0
    slash_sep: Optional[str] = None
    mixed_seps = False
    dmy_only = 0
    mdy_only = 0
    ambiguous_slash = 0
    invalid: List[str] = []

    for raw in values:
        s = raw.strip()
        if _ISO_DATE_RE.fullmatch(s):
            try:
                datetime.strptime(s, "%Y-%m-%d")
                iso_date += 1
                continue
            except ValueError:
                pass
        if _ISO_DATETIME_RE.fullmatch(s):
            norm = s.replace("T", " ")
            matched = False
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    datetime.strptime(norm, fmt)
                    matched = True
                    break
                except ValueError:
                    continue
            if matched:
                iso_dt += 1
                continue

        m = _SLASH_OR_DASH_DATE_RE.fullmatch(s)
        if m:
            p1, sep, p2, yr = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            if slash_sep is None:
                slash_sep = sep
            elif slash_sep != sep:
                mixed_seps = True
            can_dmy = 1 <= p2 <= 12 and 1 <= p1 <= 31
            can_mdy = 1 <= p1 <= 12 and 1 <= p2 <= 31
            if can_dmy:
                try:
                    datetime(yr, p2, p1)
                except ValueError:
                    can_dmy = False
            if can_mdy:
                try:
                    datetime(yr, p1, p2)
                except ValueError:
                    can_mdy = False

            if can_dmy and can_mdy:
                ambiguous_slash += 1
                continue
            if can_dmy:
                dmy_only += 1
                continue
            if can_mdy:
                mdy_only += 1
                continue

        invalid.append(s)

    valid_count = iso_date + iso_dt + dmy_only + mdy_only + ambiguous_slash
    has_iso = (iso_date + iso_dt) > 0
    has_slash = (dmy_only + mdy_only + ambiguous_slash) > 0
    is_mixed = (has_iso and has_slash) or mixed_seps or (dmy_only > 0 and mdy_only > 0)

    ambiguous_order = False
    suggested_format: Optional[str] = None
    format_options: List[str] = []

    if valid_count > 0:
        if has_iso and not has_slash:
            suggested_format = "%Y-%m-%d" if iso_dt == 0 else "iso"
            format_options = [suggested_format]
        elif has_slash and not is_mixed:
            sep = slash_sep or "/"
            dmy_fmt = f"%d{sep}%m{sep}%Y"
            mdy_fmt = f"%m{sep}%d{sep}%Y"
            if dmy_only > 0 and mdy_only == 0:
                suggested_format = dmy_fmt
                format_options = [dmy_fmt]
            elif mdy_only > 0 and dmy_only == 0:
                suggested_format = mdy_fmt
                format_options = [mdy_fmt]
            else:
                # All slash dates have p1 <= 12 and p2 <= 12: NEVER guess!
                ambiguous_order = True
                suggested_format = None
                format_options = [dmy_fmt, mdy_fmt]
        elif has_slash:
            ambiguous_order = True
            suggested_format = None
            format_options = ["iso_and_dmy", "iso_and_mdy"] if has_iso else ["%d/%m/%Y", "%m/%d/%Y"]

    return {
        "valid_count": valid_count,
        "invalid": invalid,
        "ambiguous_order": ambiguous_order,
        "is_mixed": is_mixed,
        "suggested_format": suggested_format,
        "format_options": format_options,
    }


def suggest_type_conversions(df: pl.DataFrame) -> List[Dict[str, Any]]:
    """Inspect String columns and propose type conversions requiring explicit user approval."""
    suggestions: List[Dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        if s.dtype not in (pl.Utf8, pl.String):
            continue
        non_null = [str(v).strip() for v in s.drop_nulls().to_list()]
        non_empty = [v for v in non_null if v != ""]
        if not non_empty:
            continue

        # Never suggest numeric conversion for leading-zero identifier strings ('00123', '09876543210')
        if any(_is_leading_zero_code(v) for v in non_empty):
            continue

        total = len(non_empty)
        sample_vals = non_empty[:5]

        # 1. Integer check
        int_bad: List[str] = []
        int_ok = 0
        for v in non_empty:
            try:
                _parse_int_strict_val(v)
                int_ok += 1
            except ValueError:
                if len(int_bad) < 5:
                    int_bad.append(v)

        if int_ok == total:
            suggestions.append({
                "column": col,
                "currentDtype": str(s.dtype),
                "suggestedType": "integer",
                "suggestedFormat": None,
                "formatOptions": [],
                "ambiguousDateOrder": False,
                "mixedDateFormats": False,
                "validCount": int_ok,
                "invalidCount": 0,
                "invalidSamples": [],
                "sampleValues": sample_vals,
                "requiresApproval": True,
                "reason": "All values match whole integers cleanly",
            })
            continue

        # 2. Float check
        flt_bad: List[str] = []
        flt_ok = 0
        for v in non_empty:
            try:
                _parse_float_strict_val(v)
                flt_ok += 1
            except ValueError:
                if len(flt_bad) < 5:
                    flt_bad.append(v)

        if flt_ok == total:
            suggestions.append({
                "column": col,
                "currentDtype": str(s.dtype),
                "suggestedType": "float",
                "suggestedFormat": None,
                "formatOptions": [],
                "ambiguousDateOrder": False,
                "mixedDateFormats": False,
                "validCount": flt_ok,
                "invalidCount": 0,
                "invalidSamples": [],
                "sampleValues": sample_vals,
                "requiresApproval": True,
                "reason": "All values match finite numbers cleanly",
            })
            continue

        # 3. Boolean check (strictly true/false literals; keep 'yes'/'no' categorical labels intact)
        lowers = {v.lower() for v in non_empty}
        if lowers <= {"true", "false"}:
            suggestions.append({
                "column": col,
                "currentDtype": str(s.dtype),
                "suggestedType": "boolean",
                "suggestedFormat": None,
                "formatOptions": [],
                "ambiguousDateOrder": False,
                "mixedDateFormats": False,
                "validCount": total,
                "invalidCount": 0,
                "invalidSamples": [],
                "sampleValues": sample_vals,
                "requiresApproval": True,
                "reason": "All values are boolean literals",
            })
            continue

        # 4. Datetime check (strict, never guesses DD/MM vs MM/DD)
        dt_info = _classify_date_tokens(non_empty)
        if dt_info["valid_count"] > 0 and dt_info["valid_count"] / total >= 0.8:
            inv = dt_info["invalid"]
            suggestions.append({
                "column": col,
                "currentDtype": str(s.dtype),
                "suggestedType": "datetime",
                "suggestedFormat": dt_info["suggested_format"],
                "formatOptions": dt_info["format_options"],
                "ambiguousDateOrder": dt_info["ambiguous_order"],
                "mixedDateFormats": dt_info["is_mixed"],
                "validCount": dt_info["valid_count"],
                "invalidCount": len(inv),
                "invalidSamples": inv[:5],
                "sampleValues": sample_vals,
                "requiresApproval": True,
                "reason": (
                    "Ambiguous day/month order or mixed date formats — choose date format explicitly"
                    if dt_info["ambiguous_order"]
                    else "Values match explicit date format"
                ),
            })
            continue

        # 5. Partially numeric column (e.g. 20,000 numbers + 'abc') — flag invalid values clearly
        if int_ok / total >= 0.8:
            suggestions.append({
                "column": col,
                "currentDtype": str(s.dtype),
                "suggestedType": "integer",
                "suggestedFormat": None,
                "formatOptions": [],
                "ambiguousDateOrder": False,
                "mixedDateFormats": False,
                "validCount": int_ok,
                "invalidCount": total - int_ok,
                "invalidSamples": int_bad,
                "sampleValues": sample_vals,
                "requiresApproval": True,
                "reason": f"{total - int_ok} non-integer value(s) detected (e.g. {int_bad[0]!r}); keep as text or fix invalid rows first",
            })
        elif flt_ok / total >= 0.8:
            suggestions.append({
                "column": col,
                "currentDtype": str(s.dtype),
                "suggestedType": "float",
                "suggestedFormat": None,
                "formatOptions": [],
                "ambiguousDateOrder": False,
                "mixedDateFormats": False,
                "validCount": flt_ok,
                "invalidCount": total - flt_ok,
                "invalidSamples": flt_bad,
                "sampleValues": sample_vals,
                "requiresApproval": True,
                "reason": f"{total - flt_ok} non-numeric value(s) detected (e.g. {flt_bad[0]!r}); keep as text or fix invalid rows first",
            })

    return suggestions


def _parse_single_date_strict(
    raw: str,
    *,
    date_format: Optional[str],
    dayfirst: Optional[bool],
) -> datetime:
    s = raw.strip()
    if date_format == "iso":
        if _ISO_DATE_RE.fullmatch(s):
            return datetime.strptime(s, "%Y-%m-%d")
        if _ISO_DATETIME_RE.fullmatch(s):
            norm = s.replace("T", " ")
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    return datetime.strptime(norm, fmt)
                except ValueError:
                    continue
        raise ValueError(f"Value {raw!r} does not match ISO date/datetime format")

    if date_format in ("iso_and_dmy", "iso_and_mdy") or dayfirst is not None:
        use_dmy = (date_format == "iso_and_dmy") if date_format in ("iso_and_dmy", "iso_and_mdy") else bool(dayfirst)
        if _ISO_DATE_RE.fullmatch(s):
            return datetime.strptime(s, "%Y-%m-%d")
        if _ISO_DATETIME_RE.fullmatch(s):
            norm = s.replace("T", " ")
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    return datetime.strptime(norm, fmt)
                except ValueError:
                    continue
        m = _SLASH_OR_DASH_DATE_RE.fullmatch(s)
        if m:
            sep = m.group(2)
            fmt = f"%d{sep}%m{sep}%Y" if use_dmy else f"%m{sep}%d{sep}%Y"
            return datetime.strptime(s, fmt)
        raise ValueError(f"Value {raw!r} does not match ISO or {'DD/MM/YYYY' if use_dmy else 'MM/DD/YYYY'}")

    if date_format:
        return datetime.strptime(s, date_format)

    # No explicit format supplied: allow ONLY unambiguous ISO dates; never guess slash DD/MM vs MM/DD
    if _ISO_DATE_RE.fullmatch(s):
        return datetime.strptime(s, "%Y-%m-%d")
    if _ISO_DATETIME_RE.fullmatch(s):
        norm = s.replace("T", " ")
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(norm, fmt)
            except ValueError:
                continue
    raise ValueError(f"Ambiguous or unrecognized date value {raw!r}: explicit date_format is required")


def _convert_column_strict(
    series: pl.Series,
    target_type: str,
    *,
    date_format: Optional[str] = None,
    dayfirst: Optional[bool] = None,
    on_error: str = "fail",
) -> pl.Series:
    """Strictly convert a Polars Series without silent nulls or ambiguous date guessing."""
    t = (target_type or "").strip().lower()
    if t in ("int", "integer"):
        t = "integer"
    elif t in ("float", "double"):
        t = "float"
    elif t in ("str", "string", "utf8"):
        t = "string"
    elif t in ("bool", "boolean"):
        t = "boolean"
    elif t in ("datetime", "date"):
        t = "datetime"
    else:
        raise ValueError(f"Unsupported target type: {target_type!r}")

    err_mode = (on_error or "fail").strip().lower()
    if err_mode not in ("fail", "null"):
        raise ValueError(f"Invalid on_error policy: {on_error!r}")

    if t == "string":
        return series.cast(pl.String)

    raw_vals = series.to_list()
    if t == "datetime":
        if series.dtype in (pl.Datetime, pl.Date):
            return series.cast(pl.Datetime)
        # Check ambiguity across all non-null strings before converting unless format/dayfirst is explicit
        if not date_format and dayfirst is None:
            non_null_strs = [str(v).strip() for v in raw_vals if v is not None]
            info = _classify_date_tokens(non_null_strs)
            if info["ambiguous_order"] or info["is_mixed"]:
                raise ValueError(
                    f"Column '{series.name}' has ambiguous day/month order or mixed date formats; "
                    f"specify an explicit date_format (e.g. '%d/%m/%Y', '%m/%d/%Y', 'iso_and_dmy', or 'iso_and_mdy')."
                )
            if info["suggested_format"]:
                date_format = info["suggested_format"]

    out: List[Any] = []
    bad: List[str] = []
    for v in raw_vals:
        if v is None:
            out.append(None)
            continue
        try:
            if t == "integer":
                out.append(_parse_int_strict_val(v))
            elif t == "float":
                out.append(_parse_float_strict_val(v))
            elif t == "boolean":
                out.append(_parse_bool_strict_val(v))
            elif t == "datetime":
                out.append(_parse_single_date_strict(str(v), date_format=date_format, dayfirst=dayfirst))
        except ValueError:
            if err_mode == "fail":
                bad.append(str(v))
            else:
                out.append(None)

    if bad:
        samples = ", ".join(repr(x) for x in bad[:5])
        raise ValueError(
            f"Column '{series.name}' cannot convert cleanly to {t}: "
            f"{len(bad)} invalid value(s) (samples: {samples}). Set on_error='null' explicitly to replace with null."
        )

    dtype_map = {
        "integer": pl.Int64,
        "float": pl.Float64,
        "boolean": pl.Boolean,
        "datetime": pl.Datetime,
    }
    return pl.Series(series.name, out, dtype=dtype_map[t])


def apply_approved_type_conversions(
    df: pl.DataFrame,
    conversions: List[Dict[str, Any]],
) -> Tuple[pl.DataFrame, List[str], List[str]]:
    """Apply user-approved column conversions strictly without silent nulls or guessing."""
    converted_cols: List[str] = []
    logs: List[str] = []
    for item in conversions:
        col = item.get("column")
        if not col or col not in df.columns:
            raise ValueError(f"Column '{col}' not found in dataset")
        target_type = item.get("target_type")
        date_format = item.get("date_format")
        dayfirst = item.get("dayfirst")
        on_error = item.get("on_error", "fail")

        converted_series = _convert_column_strict(
            df[col],
            str(target_type),
            date_format=date_format,
            dayfirst=dayfirst,
            on_error=on_error,
        )
        df = df.with_columns(converted_series.alias(col))
        converted_cols.append(col)
        fmt_note = f" (format={date_format})" if date_format else ""
        err_note = " [invalid->null]" if on_error == "null" else ""
        logs.append(f"Approved conversion: '{col}' -> {target_type}{fmt_note}{err_note}")
    return df, converted_cols, logs


def _coerce_datetime_series(series: pl.Series) -> pl.Series:
    """Convert Datetime/Date/ISO strings strictly without guessing ambiguous DD/MM vs MM/DD or silently nulling bad dates."""
    if series.dtype in (pl.Datetime, pl.Date):
        return series.cast(pl.Datetime)
    if series.dtype in (pl.Utf8, pl.String):
        return _convert_column_strict(series, "datetime", on_error="fail")
    raise ValueError(f"Column '{series.name}' dtype {series.dtype} cannot be parsed as datetime")


def _infer_column_type(series: pl.Series, dtype: str, unique_count: int, n_rows: int) -> str:
    dtype_str = dtype.lower()
    if "int" in dtype_str:
        if unique_count <= 20:
            return "categorical"
        return "integer"
    if "float" in dtype_str or "double" in dtype_str:
        return "float"
    if "bool" in dtype_str:
        return "boolean"
    if "date" in dtype_str or "time" in dtype_str:
        return "datetime"
    if "str" in dtype_str or "utf" in dtype_str:
        name_lower = series.name.lower()
        looks_like_id = name_lower == "id" or name_lower.endswith("_id") or "uuid" in name_lower
        if unique_count == n_rows and (n_rows >= 20 or looks_like_id):
            return "id"
        if unique_count <= 20:
            return "categorical"
        return "text"
    return "unknown"


def _detect_target(columns: List[Dict], df: pl.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Heuristically detect the likely target column and problem type."""
    target_hints = ["target", "label", "class", "y", "survived", "churn",
                    "price", "output", "result", "outcome", "fraud"]
    for col in reversed(columns):
        name = col["name"].lower()
        if any(h in name for h in target_hints):
            if col["type"] == "float":
                return col["name"], "regression"
            if col["uniqueCount"] <= 20 and col["type"] in ("integer", "categorical", "boolean"):
                return col["name"], "classification"
            elif col["type"] in ("integer", "float") and col["uniqueCount"] > 20:
                return col["name"], "regression"

    # Fallback: last numeric column
    for col in reversed(columns):
        if col["type"] in ("integer", "float") and not col.get("isPrimaryKey"):
            problem = "classification" if col["type"] != "float" and col["uniqueCount"] <= 10 else "regression"
            return col["name"], problem

    return None, None


def _compute_quality_score(
    df: pl.DataFrame,
    columns_profile: List[Dict],
    completeness: float,
) -> float:
    score = 0.0
    if completeness > 0.95:
        score += 30
    elif completeness > 0.9:
        score += 20
    elif completeness > 0.8:
        score += 10

    dup_pct = df.is_duplicated().sum() / max(len(df), 1)
    if dup_pct == 0:
        score += 20
    elif dup_pct < 0.05:
        score += 10

    has_constant = any(c.get("isConstant") for c in columns_profile)
    if not has_constant:
        score += 15

    has_high_missing = any(c.get("nullPct", 0) > 0.3 for c in columns_profile)
    if not has_high_missing:
        score += 15

    dtypes = set(c["type"] for c in columns_profile)
    score += min(20, len(dtypes) * 4)

    return min(100.0, score)


def _compute_correlations(df: pl.DataFrame, max_cols: int = 20) -> List[Dict[str, Any]]:
    """Compute pairwise Pearson correlations for numeric columns using pairwise complete observations."""
    numeric_dtypes = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        pl.Float32, pl.Float64,
    )
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in numeric_dtypes
    ][:max_cols]

    if len(numeric_cols) < 2:
        return []

    correlations = []
    # Do NOT fill nulls with 0 — pd.Series.corr natively ignores missing values pairwise
    pd_df = df.select(numeric_cols).to_pandas()

    for i, col_x in enumerate(numeric_cols):
        for col_y in numeric_cols[i + 1:]:
            try:
                val = pd_df[col_x].corr(pd_df[col_y])
                if val is not None and not math.isnan(val):
                    correlations.append({"x": col_x, "y": col_y, "value": round(float(val), 4)})
            except Exception:
                pass

    return sorted(correlations, key=lambda c: abs(c["value"]), reverse=True)[:50]


def _safe_sample(series: pl.Series, n: int = 5) -> List[Any]:
    """Return a small sample of non-null values."""
    valid = series.drop_nulls().head(n)
    return [_json_safe(v) for v in valid.to_list()]


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    except Exception:
        return None


def _json_safe(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, (int, float, str, bool)):
        return v
    return str(v)
