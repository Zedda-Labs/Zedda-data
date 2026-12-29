"""
AutoSage Core Engine — Explainability Service
Computes real SHAP values, permutation importance, ROC/PR curves,
confusion matrices, and held-out test residuals from trained pipelines.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def _map_transformed_to_base_feature(transformed_name: str, feature_columns: List[str]) -> str:
    """Map sklearn ColumnTransformer feature names ('num__age', 'cat__sex_male') back to base column."""
    clean = str(transformed_name)
    for prefix in ("num__", "cat__", "fallback__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
            break

    if clean in feature_columns:
        return clean

    # Match longest base column prefix for one-hot encoded outputs (e.g. 'contract_Month-to-month')
    matches = [col for col in feature_columns if clean.startswith(f"{col}_")]
    if matches:
        return max(matches, key=len)
    return clean


def _get_transformed_feature_names(preprocessor, X_sample: pd.DataFrame, n_transformed: int) -> List[str]:
    try:
        names = list(preprocessor.get_feature_names_out())
        if len(names) == n_transformed:
            return names
    except Exception:
        pass
    cols = list(X_sample.columns)
    if len(cols) == n_transformed:
        return cols
    return [f"feature_{i}" for i in range(n_transformed)]


def _aggregate_by_feature(
    names: List[str],
    values: np.ndarray,
    feature_columns: List[str],
) -> List[Dict[str, float]]:
    agg: Dict[str, float] = {}
    for name, val in zip(names, values):
        base = _map_transformed_to_base_feature(name, feature_columns)
        agg[base] = agg.get(base, 0.0) + float(abs(val))
    ranked = sorted(agg.items(), key=lambda x: x[1], reverse=True)
    return [{"feature": k, "importance": round(float(v), 6)} for k, v in ranked]


def compute_explainability(
    model_id: str,
    pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: Optional[List[Any]],
    feature_columns: List[str],
    problem_type: str,
    target_classes: Optional[List[str]] = None,
    *,
    is_in_sample: bool = False,
) -> Dict[str, Any]:
    """Compute real model explainability payload matching frontend ExplainabilityResult."""
    preprocessor = pipeline.named_steps.get("preprocessor") if hasattr(pipeline, "named_steps") else None
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline

    if X_test is None or len(X_test) == 0:
        X_test = X_train

    X_eval = X_test.head(200).copy()
    X_bg = X_train.head(50).copy() if X_train is not None and len(X_train) > 0 else X_eval.head(50).copy()

    if preprocessor is not None:
        X_eval_proc = np.asarray(preprocessor.transform(X_eval), dtype=float)
        X_bg_proc = np.asarray(preprocessor.transform(X_bg), dtype=float)
        t_names = _get_transformed_feature_names(preprocessor, X_eval, X_eval_proc.shape[1])
    else:
        X_eval_proc = X_eval.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        X_bg_proc = X_bg.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        t_names = list(X_eval.columns)

    # 1. Built-in Feature Importance
    feature_importance: List[Dict[str, Any]] = []
    if hasattr(model, "feature_importances_"):
        feature_importance = _aggregate_by_feature(
            t_names, np.asarray(model.feature_importances_, dtype=float), feature_columns
        )
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        mean_coef = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        feature_importance = _aggregate_by_feature(t_names, mean_coef, feature_columns)
    elif hasattr(model, "cluster_centers_"):
        centers = np.asarray(model.cluster_centers_, dtype=float)
        spread = np.std(centers, axis=0)
        feature_importance = _aggregate_by_feature(t_names, spread, feature_columns)

    # 2. Permutation Importance (held-out test set)
    perm_importance: List[Dict[str, Any]] = []
    if problem_type != "clustering" and y_test is not None and len(y_test) == len(X_test.head(200)):
        try:
            y_eval = np.asarray(y_test[:len(X_eval)])
            scoring = "accuracy" if problem_type == "classification" else "r2"
            perm = permutation_importance(
                pipeline, X_eval, y_eval,
                n_repeats=5, random_state=42, scoring=scoring, n_jobs=1,
            )
            perm_items = [
                {
                    "feature": col,
                    "importance": round(float(imp), 6),
                    "std": round(float(sd), 6),
                }
                for col, imp, sd in zip(X_eval.columns, perm.importances_mean, perm.importances_std)
            ]
            perm_importance = sorted(perm_items, key=lambda x: abs(x["importance"]), reverse=True)
        except Exception as e:
            logger.warning(f"Permutation importance skipped for {model_id}: {e}")

    # 3. Real SHAP Summary (TreeExplainer / LinearExplainer; skips gracefully if optional `shap` not installed)
    shap_summary: List[Dict[str, Any]] = []
    try:
        import shap

        X_shap = X_eval_proc[:min(60, len(X_eval_proc))]
        shap_vals = None
        if hasattr(model, "tree_") or hasattr(model, "estimators_") or hasattr(model, "get_booster") or hasattr(model, "booster_"):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_shap)
        elif hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, X_bg_proc)
            shap_vals = explainer.shap_values(X_shap)

        if shap_vals is not None:
            if isinstance(shap_vals, list):
                arrs = [np.abs(np.asarray(a, dtype=float)) for a in shap_vals]
                mean_abs = np.mean([np.mean(a, axis=0) for a in arrs], axis=0)
            else:
                arr = np.asarray(shap_vals, dtype=float)
                if arr.ndim == 3:
                    # Shape: (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
                    mean_abs = np.mean(np.abs(arr), axis=(0, 2) if arr.shape[1] == len(t_names) else (0, 1))
                else:
                    mean_abs = np.mean(np.abs(arr), axis=0)

            mean_feat_val = np.mean(np.abs(X_shap), axis=0)
            agg_shap: Dict[str, float] = {}
            agg_val: Dict[str, float] = {}
            for t_name, s_val, f_val in zip(t_names, mean_abs, mean_feat_val):
                base = _map_transformed_to_base_feature(t_name, feature_columns)
                agg_shap[base] = agg_shap.get(base, 0.0) + float(s_val)
                agg_val[base] = agg_val.get(base, 0.0) + float(f_val)

            shap_summary = sorted(
                [
                    {
                        "feature": k,
                        "value": round(agg_val.get(k, 0.0), 4),
                        "shap": round(v, 6),
                    }
                    for k, v in agg_shap.items()
                ],
                key=lambda x: x["shap"],
                reverse=True,
            )
    except Exception as e:
        logger.warning(f"SHAP computation skipped for {model_id}: {e}")

    # 4. Classification Diagnostics (Confusion Matrix, ROC, PR)
    conf_matrix = None
    roc_data = None
    pr_data = None
    residuals_data = None

    if problem_type == "classification" and y_test is not None and len(y_test) > 0:
        y_eval = np.asarray(y_test[:len(X_eval)])
        y_pred = pipeline.predict(X_eval)
        unique_int_labels = sorted(list(set(y_eval.tolist()) | set(np.asarray(y_pred).tolist())))
        cm = confusion_matrix(y_eval, y_pred, labels=unique_int_labels)
        labels_str = [
            target_classes[i] if target_classes and 0 <= i < len(target_classes) else str(i)
            for i in unique_int_labels
        ]
        conf_matrix = {
            "labels": labels_str,
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
        }

        if len(np.unique(y_eval)) == 2 and hasattr(pipeline, "predict_proba"):
            try:
                y_proba = pipeline.predict_proba(X_eval)[:, 1]
                fpr, tpr, thresholds = roc_curve(y_eval, y_proba)
                roc_auc_val = float(roc_auc_score(y_eval, y_proba))
                step_r = max(1, len(fpr) // 50)
                roc_data = {
                    "fpr": [round(float(v), 4) for v in fpr[::step_r]],
                    "tpr": [round(float(v), 4) for v in tpr[::step_r]],
                    "auc": round(roc_auc_val, 4),
                    "thresholds": [round(float(v), 4) if np.isfinite(v) else 1.0 for v in thresholds[::step_r]],
                }
                prec, rec, _ = precision_recall_curve(y_eval, y_proba)
                ap_val = float(average_precision_score(y_eval, y_proba))
                step_p = max(1, len(prec) // 50)
                pr_data = {
                    "precision": [round(float(v), 4) for v in prec[::step_p]],
                    "recall": [round(float(v), 4) for v in rec[::step_p]],
                    "ap": round(ap_val, 4),
                }
            except Exception as e:
                logger.warning(f"ROC/PR calculation skipped for {model_id}: {e}")

    elif problem_type == "regression" and y_test is not None and len(y_test) > 0:
        y_eval = np.asarray(y_test[:len(X_eval)], dtype=float)
        y_pred = np.asarray(pipeline.predict(X_eval), dtype=float)
        res = y_eval - y_pred
        cap = min(150, len(y_eval))
        residuals_data = {
            "predicted": [round(float(v), 4) for v in y_pred[:cap]],
            "actual": [round(float(v), 4) for v in y_eval[:cap]],
            "residual": [round(float(v), 4) for v in res[:cap]],
        }

    # 5. Held-out Prediction Examples
    prediction_examples: List[Dict[str, Any]] = []
    n_examples = min(5, len(X_eval))
    if n_examples > 0:
        ex_preds = pipeline.predict(X_eval.iloc[:n_examples])
        ex_probas = None
        if problem_type == "classification" and hasattr(pipeline, "predict_proba"):
            try:
                ex_probas = pipeline.predict_proba(X_eval.iloc[:n_examples])
            except Exception:
                pass

        for idx in range(n_examples):
            row_dict = {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in X_eval.iloc[idx].to_dict().items()
            }
            raw_pred = ex_preds[idx].item() if hasattr(ex_preds[idx], "item") else ex_preds[idx]
            pred_label = raw_pred
            if problem_type == "classification" and target_classes and isinstance(raw_pred, (int, np.integer)):
                if 0 <= int(raw_pred) < len(target_classes):
                    pred_label = target_classes[int(raw_pred)]

            actual_label = None
            if y_test is not None and idx < len(y_test):
                raw_act = y_test[idx]
                actual_label = raw_act
                if problem_type == "classification" and target_classes and isinstance(raw_act, (int, np.integer)):
                    if 0 <= int(raw_act) < len(target_classes):
                        actual_label = target_classes[int(raw_act)]
                elif isinstance(raw_act, (int, float)):
                    actual_label = round(float(raw_act), 4) if isinstance(raw_act, float) else raw_act

            conf = float(np.max(ex_probas[idx])) if ex_probas is not None else None
            prediction_examples.append({
                "input": row_dict,
                "prediction": round(float(pred_label), 4) if isinstance(pred_label, float) else pred_label,
                "actual": actual_label,
                "confidence": round(conf, 4) if conf is not None else None,
            })

    return {
        "modelId": model_id,
        "isInSample": bool(is_in_sample),
        "featureImportance": feature_importance,
        "permutationImportance": perm_importance,
        "shapSummary": shap_summary,
        "confusionMatrix": conf_matrix,
        "rocCurve": roc_data,
        "prCurve": pr_data,
        "residuals": residuals_data,
        "predictionExamples": prediction_examples,
    }
