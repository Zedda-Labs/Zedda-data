"""
AutoSage Core Engine — Data Service
Handles dataset ingestion (CSV, Excel, Parquet, JSON) using DuckDB for sub-second profiling
and Polars for fast multi-threaded data transformations.

This service completely replaces the browser-side Pyodide WASM engine.
"""

import io
import os
import uuid
import tempfile
import logging
import math
from typing import Optional, List, Dict, Any, Tuple

import duckdb
import polars as pl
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


def detect_format(filename: str, content_type: str = "") -> str:
    """Detect file format from extension."""
    ext = filename.rsplit(".", 1)[-1].lower()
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
    Supports CSV, Excel, Parquet, and JSON.
    """
    fmt = detect_format(filename)

    with tempfile.NamedTemporaryFile(
        suffix=f".{filename.rsplit('.', 1)[-1]}", delete=False
    ) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        if fmt == "csv":
            df = pl.read_csv(tmp_path, infer_schema_length=5000, ignore_errors=True)
        elif fmt == "excel":
            # Polars reads Excel via openpyxl
            df = pl.read_excel(tmp_path, engine="openpyxl")
        elif fmt == "parquet":
            df = pl.read_parquet(tmp_path)
        elif fmt == "json":
            df = pl.read_json(tmp_path)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
    finally:
        os.unlink(tmp_path)

    # Normalize column names to strings without special chars
    df = df.rename({col: col.strip().replace(" ", "_") for col in df.columns})
    return df


# ============================================================
# DATA PROFILING — DuckDB SQL aggregations
# ============================================================

def profile_dataframe(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Compute a complete DatasetProfile from a Polars DataFrame using DuckDB SQL.
    Returns a JSON-serializable dictionary matching the AutoSage ProfileResponse schema.
    """
    n_rows, n_cols = df.shape

    # Register the Polars DataFrame with DuckDB for SQL querying
    conn = duckdb.connect()
    conn.register("df", df)

    columns_profile = []

    for col in df.columns:
        col_data = df[col]
        dtype = str(col_data.dtype)
        null_count = col_data.null_count()
        null_pct = null_count / n_rows if n_rows > 0 else 0.0
        non_null = n_rows - null_count
        unique_count = col_data.n_unique()
        unique_pct = unique_count / n_rows if n_rows > 0 else 0.0
        is_constant = unique_count <= 1
        is_high_card = unique_count > min(0.9 * n_rows, 10000)
        is_low_card = unique_count <= 20 and not is_constant

        col_profile: Dict[str, Any] = {
            "name": col,
            "dtype": dtype,
            "type": _infer_column_type(col_data, dtype, unique_count, n_rows),
            "role": "feature",
            "nonNull": int(non_null),
            "nullCount": int(null_count),
            "nullPct": round(null_pct, 4),
            "uniqueCount": int(unique_count),
            "uniquePct": round(unique_pct, 4),
            "isConstant": bool(is_constant),
            "isHighCardinality": bool(is_high_card),
            "isLowCardinality": bool(is_low_card),
            "isPrimaryKey": bool(is_high_card and null_count == 0 and unique_count == n_rows),
            "isForeignKeyCandidate": False,
            "memoryBytes": col_data.estimated_size(),
            "issues": [],
            "sample": _safe_sample(col_data),
        }

        # Numeric stats
        if col_data.dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                               pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                               pl.Float32, pl.Float64):
            valid = col_data.drop_nulls()
            if len(valid) > 0:
                col_profile.update({
                    "min": _safe_float(valid.min()),
                    "max": _safe_float(valid.max()),
                    "mean": _safe_float(valid.mean()),
                    "median": _safe_float(valid.median()),
                    "std": _safe_float(valid.std()),
                    "q25": _safe_float(valid.quantile(0.25)),
                    "q75": _safe_float(valid.quantile(0.75)),
                })

        # Categorical stats — top value counts
        elif col_data.dtype == pl.Utf8 or is_low_card:
            try:
                counts = (
                    df.group_by(col)
                    .agg(pl.len().alias("count"))
                    .sort("count", descending=True)
                    .head(10)
                )
                col_profile["topValues"] = [
                    {"value": str(r[col]), "count": int(r["count"])}
                    for r in counts.iter_rows(named=True)
                ]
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

    # Overall stats
    total_cells = n_rows * n_cols
    total_nulls = sum(c["nullCount"] for c in columns_profile)
    completeness = 1.0 - (total_nulls / total_cells) if total_cells > 0 else 1.0
    quality_score = _compute_quality_score(df, columns_profile, completeness)

    # Correlations (numeric columns only, sampled for performance)
    correlations = _compute_correlations(df, max_cols=20)

    # Detect target column and problem type
    target_col, problem_type = _detect_target(columns_profile, df)

    return {
        "rowCount": int(n_rows),
        "colCount": int(n_cols),
        "memoryBytes": int(df.estimated_size()),
        "duplicateRowCount": int(df.is_duplicated().sum()),
        "duplicateColumnCount": 0,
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

            elif step_type == "fill_missing":
                strategy = params.get("strategy", "mean")
                value = params.get("value")
                if col and col in df.columns:
                    series = df[col]
                    if strategy == "mean" and series.dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64):
                        fill_val = series.mean()
                    elif strategy == "median" and series.dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64):
                        fill_val = series.median()
                    elif strategy == "mode":
                        mode_vals = series.drop_nulls().mode()
                        fill_val = mode_vals[0] if len(mode_vals) > 0 else None
                    elif strategy == "constant":
                        fill_val = value
                    else:
                        fill_val = series.mean() if series.dtype in (pl.Float32, pl.Float64) else None

                    if fill_val is not None:
                        df = df.with_columns(df[col].fill_null(fill_val).alias(col))
                    log.append(f"Filled missing in '{col}' with strategy: {strategy}")

            elif step_type == "drop_missing":
                if col:
                    threshold = params.get("threshold", 0.5)
                    null_pct = df[col].null_count() / len(df) if len(df) > 0 else 0
                    if null_pct > threshold:
                        df = df.drop(col)
                        log.append(f"Dropped column '{col}' ({null_pct:.1%} missing > {threshold:.0%} threshold)")
                else:
                    before = len(df)
                    df = df.drop_nulls()
                    log.append(f"Dropped {before - len(df)} rows with any missing values")

            elif step_type == "remove_duplicates":
                before = len(df)
                df = df.unique()
                log.append(f"Removed {before - len(df)} duplicate rows")

            elif step_type == "clip_outliers":
                method = params.get("method", "iqr")
                if col and col in df.columns:
                    series = df[col]
                    if series.dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64):
                        if method == "iqr":
                            q25 = series.quantile(0.25)
                            q75 = series.quantile(0.75)
                            iqr = q75 - q25
                            low, high = q25 - 1.5 * iqr, q75 + 1.5 * iqr
                            df = df.with_columns(df[col].clip(low, high).alias(col))
                            log.append(f"Clipped outliers in '{col}' using IQR method")
                        elif method == "zscore":
                            mean = series.mean()
                            std = series.std()
                            if std and std > 0:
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


# ============================================================
# HELPERS
# ============================================================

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
        if unique_count <= 20:
            return "categorical"
        if unique_count == n_rows:
            return "id"
        return "text"
    return "unknown"


def _detect_target(columns: List[Dict], df: pl.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Heuristically detect the likely target column and problem type."""
    target_hints = ["target", "label", "class", "y", "survived", "churn",
                    "price", "output", "result", "outcome", "fraud"]
    for col in reversed(columns):
        name = col["name"].lower()
        if any(h in name for h in target_hints):
            if col["uniqueCount"] <= 20 and col["type"] in ("integer", "categorical", "boolean"):
                return col["name"], "classification"
            elif col["type"] in ("integer", "float") and col["uniqueCount"] > 20:
                return col["name"], "regression"

    # Fallback: last numeric column
    for col in reversed(columns):
        if col["type"] in ("integer", "float") and not col.get("isPrimaryKey"):
            problem = "classification" if col["uniqueCount"] <= 10 else "regression"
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
    """Compute pairwise Pearson correlations for numeric columns."""
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32)
    ][:max_cols]

    if len(numeric_cols) < 2:
        return []

    correlations = []
    numeric_df = df.select(numeric_cols).fill_null(0)
    pd_df = numeric_df.to_pandas()

    for i, col_x in enumerate(numeric_cols):
        for col_y in numeric_cols[i + 1:]:
            try:
                val = pd_df[col_x].corr(pd_df[col_y])
                if not math.isnan(val):
                    correlations.append({"x": col_x, "y": col_y, "value": round(val, 4)})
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
