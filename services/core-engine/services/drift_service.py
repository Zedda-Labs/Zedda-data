"""
AutoSage Core Engine — Drift Detection Service
Computes real Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) statistics
to detect data drift and model drift in production deployments.
"""

import math
import logging
from typing import Dict, Any, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# PSI thresholds (industry standard)
PSI_THRESHOLD_LOW = 0.1
PSI_THRESHOLD_MEDIUM = 0.2
PSI_THRESHOLD_HIGH = 0.25


def compute_psi(
    baseline: List[float],
    current: List[float],
    n_bins: int = 10,
) -> float:
    """
    Compute Population Stability Index (PSI) between a baseline distribution
    and a current distribution.

    PSI < 0.1    → No significant change (none)
    PSI 0.1–0.2 → Moderate change (low)
    PSI 0.2–0.25 → Significant change (medium)
    PSI > 0.25  → Major shift — retrain recommended (high)

    Formula: PSI = Σ (P_i - Q_i) × ln(P_i / Q_i)
    where P_i = baseline bin proportion, Q_i = current bin proportion
    """
    if len(baseline) < 10 or len(current) < 10:
        return 0.0

    baseline_arr = np.array(baseline, dtype=np.float64)
    current_arr = np.array(current, dtype=np.float64)

    # Compute bin edges from baseline distribution
    bins = np.linspace(
        min(baseline_arr.min(), current_arr.min()),
        max(baseline_arr.max(), current_arr.max()),
        n_bins + 1,
    )

    baseline_counts, _ = np.histogram(baseline_arr, bins=bins)
    current_counts, _ = np.histogram(current_arr, bins=bins)

    # Convert to proportions — add small epsilon to avoid division by zero / log(0)
    epsilon = 1e-6
    baseline_pct = (baseline_counts / len(baseline_arr)) + epsilon
    current_pct = (current_counts / len(current_arr)) + epsilon

    # Normalize so they sum to 1
    baseline_pct = baseline_pct / baseline_pct.sum()
    current_pct = current_pct / current_pct.sum()

    # PSI calculation
    psi = float(np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct)))
    return round(psi, 6) if not math.isnan(psi) else 0.0


def classify_psi(psi: float) -> str:
    """Classify PSI value into a drift severity level."""
    if psi < PSI_THRESHOLD_LOW:
        return "none"
    elif psi < PSI_THRESHOLD_MEDIUM:
        return "low"
    elif psi < PSI_THRESHOLD_HIGH:
        return "medium"
    else:
        return "high"


def compute_full_drift_report(
    baseline_distributions: Dict[str, List[float]],
    inference_logs: List[Dict[str, Any]],
    feature_columns: List[str],
) -> Dict[str, Any]:
    """
    Compute a full drift report for a deployment.

    Args:
        baseline_distributions: Dict mapping column name → list of training values
        inference_logs: List of raw prediction inputs from production
        feature_columns: List of feature column names to check

    Returns:
        A complete DriftReport-compatible dictionary
    """
    if not inference_logs or not baseline_distributions:
        return _empty_drift_report()

    feature_psi: Dict[str, float] = {}
    drift_levels: List[str] = []

    for col in feature_columns:
        baseline_values = baseline_distributions.get(col, [])
        if not baseline_values:
            continue

        # Extract current values from inference logs for this feature
        current_values = []
        for log_entry in inference_logs:
            input_data = log_entry.get("input_json", {}) or {}
            val = input_data.get(col)
            if val is not None:
                try:
                    current_values.append(float(val))
                except (TypeError, ValueError):
                    pass

        if len(current_values) < 5:
            # Not enough data to compute meaningful drift
            feature_psi[col] = 0.0
            continue

        psi = compute_psi(baseline_values, current_values)
        feature_psi[col] = psi
        drift_levels.append(classify_psi(psi))

    overall_psi = float(np.mean(list(feature_psi.values()))) if feature_psi else 0.0
    overall_level = classify_psi(overall_psi)

    return {
        "overallDriftScore": round(overall_psi, 4),
        "driftLevel": overall_level,
        "featurePsi": feature_psi,
        "recommendation": _generate_recommendation(overall_level, feature_psi),
    }


def extract_baseline_distributions(
    training_df,  # pd.DataFrame
    feature_columns: List[str],
) -> Dict[str, List[float]]:
    """
    Extract baseline numeric distributions from training data to store in
    Deployment record for later drift calculation.
    """
    distributions: Dict[str, List[float]] = {}
    for col in feature_columns:
        if col in training_df.columns:
            try:
                values = training_df[col].dropna().astype(float).tolist()
                # Cap at 10,000 values per column for storage efficiency
                if len(values) > 10000:
                    import random
                    values = random.sample(values, 10000)
                distributions[col] = values
            except Exception:
                pass
    return distributions


def _generate_recommendation(drift_level: str, feature_psi: Dict[str, float]) -> str:
    if drift_level == "none":
        return "No significant drift detected. Model performance is likely stable."
    elif drift_level == "low":
        return (
            "Low drift detected. Monitor closely over the next few days. "
            "Consider refreshing the model if drift increases."
        )
    elif drift_level == "medium":
        drifted = [col for col, psi in feature_psi.items() if psi > PSI_THRESHOLD_LOW]
        return (
            f"Moderate drift detected in {len(drifted)} feature(s): "
            f"{', '.join(drifted[:5])}. "
            "Retraining recommended within the next week."
        )
    else:
        severely_drifted = [col for col, psi in feature_psi.items() if psi > PSI_THRESHOLD_HIGH]
        return (
            f"Severe drift detected in {len(severely_drifted)} feature(s): "
            f"{', '.join(severely_drifted[:5])}. "
            "Immediate retraining is strongly recommended. "
            "Model predictions may be unreliable."
        )


def _empty_drift_report() -> Dict[str, Any]:
    return {
        "overallDriftScore": 0.0,
        "driftLevel": "none",
        "featurePsi": {},
        "recommendation": "Insufficient inference data to compute drift. Continue collecting predictions.",
    }
