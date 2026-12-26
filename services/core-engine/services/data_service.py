"""
AutoSage Core Engine — Data Service
Handles dataset ingestion (CSV, Excel, Parquet, JSON) using DuckDB for sub-second profiling
and Polars for fast multi-threaded data transformations.

This service completely replaces the browser-side Pyodide WASM engine.
"""

import io
import os
import re
import uuid
import tempfile
import logging
import math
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


def load_to_polars(file_bytes: bytes, filename: str) -> pl.DataFrame:
    """
    Load file bytes into a Polars DataFrame.
    Supports CSV, Excel, Parquet, and JSON with strict temp suffix allowlisting.
    """
    fmt = detect_format(filename)
    safe_suffix = _safe_temp_suffix(filename, fmt)

    with tempfile.NamedTemporaryFile(
        suffix=safe_suffix, delete=False
    ) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        if fmt == "csv":
            try:
                df = pl.read_csv(tmp_path, infer_schema_length=10000, try_parse_dates=True)
            except UnicodeDecodeError:
                df = pl.read_csv(
                    tmp_path,
                    infer_schema_length=10000,
                    try_parse_dates=True,
                    encoding="utf8-lossy",
                )
        elif fmt == "excel":
            df = pl.read_excel(tmp_path, engine="openpyxl")
        elif fmt == "parquet":
            df = pl.read_parquet(tmp_path)
        elif fmt == "json":
            df = pl.read_json(tmp_path)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
    finally:
        os.unlink(tmp_path)

    # Normalize and deduplicate column names safely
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
                if col and col in df.columns:
                    type_map = {
                        "float": pl.Float64,
                        "int": pl.Int64,
                        "integer": pl.Int64,
                        "str": pl.Utf8,
                        "string": pl.Utf8,
                        "bool": pl.Boolean,
                        "boolean": pl.Boolean,
                    }
                    target_dtype = type_map.get(new_type, pl.Float64)
                    df = df.with_columns(pl.col(col).cast(target_dtype, strict=False).alias(col))
                    log.append(f"Converted '{col}' to {new_type}")

            elif step_type == "parse_datetime":
                if col and col in df.columns:
                    parsed = _coerce_datetime_series(df[col])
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

        # Drop constant columns
        if col.get("isConstant"):
            steps.append({"type": "drop_column", "column": name, "params": {},
                          "reason": "Constant column has no variance"})
            continue

        # Drop columns with >80% missing
        if col.get("nullPct", 0) > 0.8:
            steps.append({"type": "drop_column", "column": name, "params": {},
                          "reason": f"{col['nullPct']:.1%} missing — too high to impute"})
            continue

        # Fill missing values for numeric columns
        if col.get("nullPct", 0) > 0 and col.get("type") in ("integer", "float"):
            strategy = "median" if col.get("nullPct", 0) < 0.3 else "mean"
            steps.append({"type": "fill_missing", "column": name,
                          "params": {"strategy": strategy}, "reason": f"Fill {col['nullPct']:.1%} missing values"})

        # Fill missing values for categorical columns
        if col.get("nullPct", 0) > 0 and col.get("type") == "categorical":
            steps.append({"type": "fill_missing", "column": name,
                          "params": {"strategy": "mode"}, "reason": "Fill categorical missing with mode"})

    # Always add remove_duplicates if any exist
    if profile.get("duplicateRowCount", 0) > 0:
        steps.append({"type": "remove_duplicates", "column": None, "params": {},
                      "reason": f"Remove {profile['duplicateRowCount']} duplicate rows"})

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
# HELPERS
# ============================================================

def _coerce_datetime_series(series: pl.Series) -> pl.Series:
    """Convert Datetime/Date/Utf8 strings into a Polars Datetime series cleanly."""
    if series.dtype in (pl.Datetime, pl.Date):
        return series.cast(pl.Datetime)
    if series.dtype in (pl.Utf8, pl.String):
        parsed = pd.to_datetime(series.to_pandas(), errors="coerce", format="mixed")
        return pl.Series(series.name, parsed).cast(pl.Datetime, strict=False)
    return pl.Series(series.name, [None] * len(series), dtype=pl.Datetime)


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
        valid = series.drop_nulls().head(100)
        if len(valid) > 0:
            sample_vals = valid.to_list()
            # Heuristic: check date-like characters before trying heavy datetime parser
            date_like = sum(1 for v in sample_vals if isinstance(v, str) and ("-" in v or "/" in v) and any(ch.isdigit() for ch in v))
            if date_like / len(sample_vals) >= 0.8:
                parsed = pd.to_datetime(pd.Series(sample_vals), errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.8:
                    return "datetime"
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
