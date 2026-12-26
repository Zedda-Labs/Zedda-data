"""
AutoSage Core Engine — Drift Detection Service
Computes real quantile Population Stability Index (PSI), Kolmogorov-Smirnov (KS) statistics,
categorical feature shift, and prediction distribution drift.
"""

import math
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# PSI thresholds (industry standard)
PSI_THRESHOLD_LOW = 0.1
PSI_THRESHOLD_MEDIUM = 0.2
PSI_THRESHOLD_HIGH = 0.25


def classify_psi(psi: float) -> str:
    """Classify PSI value into a drift severity level."""
    if psi < PSI_THRESHOLD_LOW:
        return "none"
    if psi < PSI_THRESHOLD_MEDIUM:
        return "low"
    if psi < PSI_THRESHOLD_HIGH:
        return "medium"
    return "high"


def compute_psi(
    baseline: List[float],
    current: List[float],
    n_bins: int = 10,
) -> float:
    """
    Compute quantile-based Population Stability Index (PSI) between baseline and current numeric values.
    Uses baseline quantiles with open outer (-inf, +inf) bounds so outliers fall cleanly into end bins.
    """
    if len(baseline) < 5 or len(current) < 5:
        return 0.0

    baseline_arr = np.asarray(baseline, dtype=np.float64)
    current_arr = np.asarray(current, dtype=np.float64)
    baseline_arr = baseline_arr[np.isfinite(baseline_arr)]
    current_arr = current_arr[np.isfinite(current_arr)]
    if len(baseline_arr) < 5 or len(current_arr) < 5:
        return 0.0

    # If low-cardinality discrete values, compare discrete buckets directly
    unique_base = np.unique(baseline_arr)
    if len(unique_base) <= n_bins:
        return _compute_discrete_psi(
            [str(v) for v in baseline_arr],
            [str(v) for v in current_arr],
        )

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    inner_edges = np.unique(np.quantile(baseline_arr, quantiles[1:-1]))
    if len(inner_edges) == 0:
        return 0.0

    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    baseline_counts, _ = np.histogram(baseline_arr, bins=edges)
    current_counts, _ = np.histogram(current_arr, bins=edges)

    epsilon = 1e-6
    baseline_pct = (baseline_counts / len(baseline_arr)) + epsilon
    current_pct = (current_counts / len(current_arr)) + epsilon
    baseline_pct = baseline_pct / baseline_pct.sum()
    current_pct = current_pct / current_pct.sum()

    psi = float(np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct)))
    return round(max(0.0, psi), 6) if math.isfinite(psi) else 0.0


def _compute_discrete_psi(baseline_cats: List[str], current_cats: List[str]) -> float:
    """Compute PSI across categorical/discrete string labels."""
    if len(baseline_cats) < 5 or len(current_cats) < 5:
        return 0.0
    categories = sorted(set(baseline_cats) | set(current_cats))
    b_total = len(baseline_cats)
    c_total = len(current_cats)
    b_counts: Dict[str, int] = {}
    c_counts: Dict[str, int] = {}
    for v in baseline_cats:
        b_counts[v] = b_counts.get(v, 0) + 1
    for v in current_cats:
        c_counts[v] = c_counts.get(v, 0) + 1

    epsilon = 1e-6
    b_vec = np.array([(b_counts.get(k, 0) / b_total) + epsilon for k in categories], dtype=np.float64)
    c_vec = np.array([(c_counts.get(k, 0) / c_total) + epsilon for k in categories], dtype=np.float64)
    b_vec /= b_vec.sum()
    c_vec /= c_vec.sum()
    psi = float(np.sum((c_vec - b_vec) * np.log(c_vec / b_vec)))
    return round(max(0.0, psi), 6) if math.isfinite(psi) else 0.0


def _compute_ks(baseline: List[float], current: List[float]) -> Tuple[float, float]:
    """Compute real 2-sample Kolmogorov-Smirnov test statistic and p-value."""
    if len(baseline) < 5 or len(current) < 5:
        return 0.0, 1.0
    b_arr = np.asarray(baseline, dtype=np.float64)
    c_arr = np.asarray(current, dtype=np.float64)
    b_arr = b_arr[np.isfinite(b_arr)]
    c_arr = c_arr[np.isfinite(c_arr)]
    if len(b_arr) < 5 or len(c_arr) < 5:
        return 0.0, 1.0
    try:
        from scipy.stats import ks_2samp

        res = ks_2samp(b_arr, c_arr)
        stat = float(res.statistic)
        pval = float(res.pvalue)
        return (
            round(stat, 6) if math.isfinite(stat) else 0.0,
            round(pval, 6) if math.isfinite(pval) else 1.0,
        )
    except Exception:
        return 0.0, 1.0


def extract_baseline_distributions(
    training_df,  # pd.DataFrame
    feature_columns: List[str],
    target_series=None,
) -> Dict[str, Any]:
    """
    Extract baseline numeric & categorical distributions from training data.
    Backward-compatible with numeric List[float] entries and typed baseline dicts.
    """
    distributions: Dict[str, Any] = {}
    for col in feature_columns:
        if col not in training_df.columns:
            continue
        series = training_df[col].dropna()
        if len(series) == 0:
            continue
        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
            values = series.astype(float).tolist()
            if len(values) > 5000:
                step = max(1, len(values) // 5000)
                values = values[::step][:5000]
            distributions[col] = values
        else:
            cats = series.astype(str).tolist()
            if len(cats) > 5000:
                step = max(1, len(cats) // 5000)
                cats = cats[::step][:5000]
            distributions[col] = {"kind": "categorical", "values": cats}

    if target_series is not None:
        t_valid = target_series.dropna()
        if len(t_valid) > 0:
            if pd.api.types.is_numeric_dtype(t_valid.dtype) and not pd.api.types.is_bool_dtype(t_valid.dtype) and len(t_valid.unique()) > 20:
                vals = t_valid.astype(float).tolist()[:5000]
                distributions["__target__"] = {"kind": "numeric", "values": vals}
            else:
                vals = [str(v) for v in t_valid.tolist()[:5000]]
                distributions["__target__"] = {"kind": "categorical", "values": vals}

    return distributions


def compute_full_drift_report(
    baseline_distributions: Dict[str, Any],
    inference_logs: List[Dict[str, Any]],
    feature_columns: List[str],
) -> Dict[str, Any]:
    """
    Compute real PSI + KS feature drift and prediction distribution drift.
    """
    if not inference_logs or not baseline_distributions:
        return _empty_drift_report()

    feature_psi: Dict[str, float] = {}
    feature_details: List[Dict[str, Any]] = []
    baseline_counts: List[int] = []

    for col in feature_columns:
        base_entry = baseline_distributions.get(col)
        if not base_entry:
            continue

        # Backward compatibility: base_entry can be List[float/str] or {"kind": ..., "values": ...}
        is_cat_entry = isinstance(base_entry, dict) and base_entry.get("kind") == "categorical"
        raw_base_list = base_entry if isinstance(base_entry, list) else (base_entry.get("values", []) if isinstance(base_entry, dict) else [])
        base_vals_num: Optional[List[float]] = None
        if not is_cat_entry:
            try:
                parsed = [float(v) for v in raw_base_list]
                if all(math.isfinite(x) for x in parsed):
                    base_vals_num = parsed
                else:
                    is_cat_entry = True
            except (TypeError, ValueError):
                is_cat_entry = True

        if is_cat_entry:
            base_vals = [str(v) for v in raw_base_list]
            baseline_counts.append(len(base_vals))
            curr_vals = []
            for entry in inference_logs:
                val = (entry.get("input_json") or {}).get(col)
                if val is not None:
                    curr_vals.append(str(val))
            psi = _compute_discrete_psi(base_vals, curr_vals)
            feature_psi[col] = psi
            feature_details.append({
                "feature": col,
                "psi": psi,
                "ksStat": 0.0,
                "ksPValue": 1.0,
                "driftLevel": classify_psi(psi),
            })
        else:
            base_vals = base_vals_num or []
            baseline_counts.append(len(base_vals))
            curr_vals: List[float] = []
            for entry in inference_logs:
                val = (entry.get("input_json") or {}).get(col)
                if val is not None:
                    try:
                        f = float(val)
                        if math.isfinite(f):
                            curr_vals.append(f)
                    except (TypeError, ValueError):
                        pass

            psi = compute_psi(base_vals, curr_vals)
            ks_stat, ks_p = _compute_ks(base_vals, curr_vals)
            feature_psi[col] = psi
            feature_details.append({
                "feature": col,
                "psi": psi,
                "ksStat": ks_stat,
                "ksPValue": ks_p,
                "driftLevel": classify_psi(psi),
            })

    # Prediction distribution drift (comparing logged outputs vs training target distribution)
    pred_drift = {"psi": 0.0, "driftLevel": "none", "distributionShift": 0.0}
    target_base = baseline_distributions.get("__target__")
    if target_base and len(inference_logs) >= 5:
        raw_preds = [
            (entry.get("output_json") or {}).get("prediction")
            for entry in inference_logs
            if (entry.get("output_json") or {}).get("prediction") is not None
        ]
        if len(raw_preds) >= 5:
            if isinstance(target_base, dict) and target_base.get("kind") == "numeric":
                try:
                    b_num = [float(v) for v in target_base.get("values", [])]
                    c_num = [float(v) for v in raw_preds]
                    p_psi = compute_psi(b_num, c_num)
                    p_ks, _ = _compute_ks(b_num, c_num)
                    pred_drift = {
                        "psi": p_psi,
                        "driftLevel": classify_psi(p_psi),
                        "distributionShift": p_ks,
                    }
                except Exception:
                    pass
            else:
                b_str = [str(v) for v in (target_base.get("values", []) if isinstance(target_base, dict) else target_base)]
                c_str = [str(v) for v in raw_preds]
                p_psi = _compute_discrete_psi(b_str, c_str)
                pred_drift = {
                    "psi": p_psi,
                    "driftLevel": classify_psi(p_psi),
                    "distributionShift": p_psi,
                }

    psi_values = list(feature_psi.values())
    mean_psi = float(np.mean(psi_values)) if psi_values else 0.0
    max_psi = float(np.max(psi_values)) if psi_values else 0.0
    overall_psi = max_psi
    overall_level = classify_psi(overall_psi)
    drifted_features = [col for col, psi in feature_psi.items() if psi >= PSI_THRESHOLD_MEDIUM]
    drifted_feature_count = len(drifted_features)
    baseline_rows = max(baseline_counts) if baseline_counts else 0

    return {
        "overallDriftScore": round(overall_psi, 4),
        "maxFeaturePsi": round(max_psi, 4),
        "meanFeaturePsi": round(mean_psi, 4),
        "driftedFeatureCount": drifted_feature_count,
        "driftedFeatures": drifted_features,
        "driftLevel": overall_level,
        "featurePsi": feature_psi,
        "featureDetails": feature_details,
        "predictionDrift": pred_drift,
        "baselineRowCount": baseline_rows,
        "recommendation": _generate_recommendation(overall_level, feature_psi, len(inference_logs)),
    }


def _generate_recommendation(drift_level: str, feature_psi: Dict[str, float], n_logs: int) -> str:
    if n_logs < 5:
        return f"Only {n_logs} prediction log(s) collected; at least 5 needed for statistical PSI/KS drift."
    if drift_level == "none":
        return "No significant drift detected. Model performance is likely stable."
    if drift_level == "low":
        return (
            "Low drift detected. Monitor closely over the next few days. "
            "Consider refreshing the model if drift increases."
        )
    if drift_level == "medium":
        drifted = [col for col, psi in feature_psi.items() if psi >= PSI_THRESHOLD_LOW]
        return (
            f"Moderate drift detected in {len(drifted)} feature(s): "
            f"{', '.join(drifted[:5])}. Retraining recommended soon."
        )
    severely_drifted = [col for col, psi in feature_psi.items() if psi >= PSI_THRESHOLD_HIGH]
    return (
        f"Severe drift detected in {len(severely_drifted)} feature(s): "
        f"{', '.join(severely_drifted[:5])}. Immediate retraining strongly recommended."
    )


def _empty_drift_report() -> Dict[str, Any]:
    return {
        "overallDriftScore": 0.0,
        "maxFeaturePsi": 0.0,
        "meanFeaturePsi": 0.0,
        "driftedFeatureCount": 0,
        "driftedFeatures": [],
        "driftLevel": "none",
        "featurePsi": {},
        "featureDetails": [],
        "predictionDrift": {"psi": 0.0, "driftLevel": "none", "distributionShift": 0.0},
        "baselineRowCount": 0,
        "recommendation": "Insufficient inference data to compute drift. Send prediction requests first.",
    }
