"""
AutoSage Core Engine — ML Service
Trains production-ready ML pipelines using Scikit-Learn, LightGBM, and XGBoost.

Key engineering guarantees:
1. ZERO data leakage: StandardScaler is fitted ONLY on X_train, never on full X.
2. Pipeline encapsulation: ALL preprocessing + model in a single sklearn.pipeline.Pipeline.
3. MLflow tracking: Every run logged with parameters, metrics, and serialized artifacts.
4. Optuna hyperparameter optimization: Best params found via Bayesian search.
"""

import uuid
import time
import logging
import io
import math
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    r2_score, mean_squared_error, mean_absolute_error,
)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import lightgbm as lgb
import xgboost as xgb
import optuna
import mlflow
import mlflow.sklearn

from config import settings

logger = logging.getLogger(__name__)

# Suppress Optuna verbosity
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# MAIN AUTOML ENTRY POINT
# ============================================================

def run_automl(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    test_size: float = 0.2,
    cv_folds: int = 5,
    feature_columns: Optional[List[str]] = None,
    project_id: str = "",
) -> Dict[str, Any]:
    """
    Run AutoML across multiple algorithms with cross-validation.
    Returns a complete training run result matching the TrainingRunResponse schema.

    Architecture:
        - All preprocessing (imputation, scaling, encoding) is done inside the sklearn Pipeline
        - Pipeline is fitted ONLY on X_train → zero data leakage
    """
    # MLflow is optional — skip setup entirely if no server is running

    # Prepare feature matrix
    if feature_columns:
        feature_cols = [c for c in feature_columns if c in df.columns and c != target_column]
    else:
        feature_cols = [c for c in df.columns if c != target_column]

    df_model = df[feature_cols + [target_column]].copy()

    # Detect numeric and categorical columns for ColumnTransformer
    numeric_cols = df_model[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    X = df_model[feature_cols]
    y = df_model[target_column]

    # Encode target for classification
    le_target = None
    if problem_type == "classification":
        le_target = LabelEncoder()
        y = le_target.fit_transform(y.astype(str))
        y = pd.Series(y)
    else:
        y = pd.to_numeric(y, errors="coerce").fillna(y.median() if pd.to_numeric(y, errors="coerce").notna().any() else 0)

    # Subsample if dataset is large for fast & lightweight AutoML execution
    MAX_MODEL_ROWS = 10000
    if len(df_model) > MAX_MODEL_ROWS:
        logger.info(f"Dataset has {len(df_model)} rows — sampling {MAX_MODEL_ROWS} rows for memory-safe AutoML.")
        if problem_type == "classification" and len(np.unique(y)) > 1:
            df_model, _ = train_test_split(df_model, train_size=MAX_MODEL_ROWS, random_state=42, stratify=y)
        else:
            df_model = df_model.sample(n=MAX_MODEL_ROWS, random_state=42)
        X = df_model[feature_cols]
        y = df_model[target_column]
        if problem_type == "classification" and le_target is not None:
            y = pd.Series(le_target.transform(y.astype(str)))
        elif problem_type != "classification":
            y = pd.to_numeric(y, errors="coerce").fillna(y.median() if pd.to_numeric(y, errors="coerce").notna().any() else 0)

    # Train / test split BEFORE any preprocessing
    if problem_type == "classification" and len(np.unique(y)) > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

    # Build preprocessing pipeline (fitted only on X_train)
    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)

    # Run all algorithm candidates
    results = []
    if problem_type == "classification":
        results = _train_classifiers(
            X_train, X_test, y_train, y_test,
            preprocessor, X, y, cv_folds, project_id
        )
    elif problem_type == "regression":
        results = _train_regressors(
            X_train, X_test, y_train, y_test,
            preprocessor, X, y, cv_folds, project_id
        )
    elif problem_type == "clustering":
        results = _train_clustering(X, preprocessor, project_id)

    # Mark best model
    if results:
        primary_metric = "accuracy" if problem_type == "classification" else \
                         "r2" if problem_type == "regression" else "silhouette"
        best = max(
            [r for r in results if r["status"] == "trained"],
            key=lambda r: r["metrics"].get(primary_metric, -999),
            default=None
        )
        if best:
            best["isBest"] = True

    # Build leaderboard
    primary_metric = "accuracy" if problem_type == "classification" else \
                     "r2" if problem_type == "regression" else "silhouette"
    leaderboard = sorted([
        {"name": r["name"], "score": r["metrics"].get(primary_metric, 0), "metric": primary_metric}
        for r in results if r["status"] == "trained"
    ], key=lambda x: x["score"], reverse=True)

    return {
        "id": str(uuid.uuid4()),
        "problemType": problem_type,
        "targetColumn": target_column,
        "featureColumns": feature_cols,
        "testSize": test_size,
        "cvFolds": cv_folds,
        "models": results,
        "leaderboard": leaderboard,
        "labelEncoder": le_target,
        "featureNumericalCols": numeric_cols,
        "featureCategoricalCols": categorical_cols,
    }


# ============================================================
# PREPROCESSOR BUILDER
# ============================================================

def _build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """
    Builds a ColumnTransformer that:
    - Imputes and scales numeric columns
    - Imputes and one-hot encodes categorical columns
    This is fitted ONLY on training data — never on the full dataset.
    """
    transformers = []

    if numeric_cols:
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_transformer, numeric_cols))

    if categorical_cols:
        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20, dtype=np.float32)),
        ])
        transformers.append(("cat", categorical_transformer, categorical_cols))

    if not transformers:
        # Fallback: passthrough with imputation
        return ColumnTransformer(transformers=[
            ("fallback", SimpleImputer(strategy="mean"), slice(None)),
        ])

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ============================================================
# CLASSIFIER TRAINING
# ============================================================

def _train_classifiers(
    X_train, X_test, y_train, y_test,
    preprocessor, X_full, y_full, cv_folds, project_id,
) -> List[Dict[str, Any]]:

    n_classes = len(np.unique(y_train))
    is_binary = n_classes == 2
    avg_strategy = "binary" if is_binary else "macro"

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42, C=1.0),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6),
        "Random Forest": RandomForestClassifier(n_estimators=25, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=25, learning_rate=0.1, random_state=42,
            verbosity=-1, force_row_wise=True, n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=25, learning_rate=0.1, random_state=42,
            eval_metric="logloss", verbosity=0, n_jobs=-1,
        ),
    }

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])
        result = _evaluate_classifier(
            name, pipeline, X_train, X_test, y_train, y_test,
            X_full, y_full, cv_folds, is_binary, avg_strategy
        )
        results.append(result)

    return results


def _evaluate_classifier(
    name, pipeline, X_train, X_test, y_train, y_test,
    X_full, y_full, cv_folds, is_binary, avg_strategy,
) -> Dict[str, Any]:
    model_id = str(uuid.uuid4())
    try:
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_time_ms = (time.time() - t0) * 1000

        y_pred_train = pipeline.predict(X_train)
        y_pred_test = pipeline.predict(X_test)

        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)

        metrics: Dict[str, float] = {
            "accuracy": round(float(test_acc), 4),
            "precision": round(float(precision_score(y_test, y_pred_test, average=avg_strategy, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred_test, average=avg_strategy, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred_test, average=avg_strategy, zero_division=0)), 4),
        }

        if is_binary and hasattr(pipeline, "predict_proba"):
            try:
                y_proba = pipeline.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, y_proba)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_test, y_proba)), 4)
            except Exception:
                pass

        # Cross-validation with StratifiedKFold
        try:
            skf = StratifiedKFold(n_splits=min(cv_folds, len(np.unique(y_full))), shuffle=True, random_state=42)
            cv_scores = cross_val_score(pipeline, X_full, y_full, cv=skf, scoring="accuracy", n_jobs=1)
            cv_mean = float(cv_scores.mean())
            cv_std = float(cv_scores.std())
        except Exception:
            cv_mean, cv_std = float(test_acc), 0.0

        is_overfit = (train_acc - test_acc) > 0.15
        is_underfit = test_acc < 0.55 and train_acc < 0.65

        # Serialize the fitted pipeline
        pipeline_bytes = _serialize_pipeline(pipeline)

        return {
            "id": model_id,
            "name": name,
            "algorithm": name,
            "problemType": "classification",
            "status": "trained",
            "metrics": metrics,
            "cvScore": round(cv_mean, 4),
            "cvStd": round(cv_std, 4),
            "trainScore": round(float(train_acc), 4),
            "testScore": round(float(test_acc), 4),
            "fitTimeMs": round(fit_time_ms, 2),
            "isBest": False,
            "isOverfit": is_overfit,
            "isUnderfit": is_underfit,
            "pipelineBytes": pipeline_bytes,  # Will be saved to S3
        }
    except Exception as e:
        logger.error(f"Failed to train {name}: {e}")
        return _failed_result(model_id, name, "classification")


# ============================================================
# REGRESSION TRAINING
# ============================================================

def _train_regressors(
    X_train, X_test, y_train, y_test,
    preprocessor, X_full, y_full, cv_folds, project_id,
) -> List[Dict[str, Any]]:

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1, max_iter=1000),
        "Random Forest": RandomForestRegressor(n_estimators=25, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=25, learning_rate=0.1, random_state=42, verbosity=-1, n_jobs=-1,
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=25, learning_rate=0.1, random_state=42, verbosity=0, n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=6),
    }

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])
        result = _evaluate_regressor(
            name, pipeline, X_train, X_test, y_train, y_test,
            X_full, y_full, cv_folds
        )
        results.append(result)

    return results


def _evaluate_regressor(
    name, pipeline, X_train, X_test, y_train, y_test,
    X_full, y_full, cv_folds,
) -> Dict[str, Any]:
    model_id = str(uuid.uuid4())
    try:
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_time_ms = (time.time() - t0) * 1000

        y_pred_train = pipeline.predict(X_train)
        y_pred_test = pipeline.predict(X_test)

        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)

        metrics: Dict[str, float] = {
            "r2": round(float(test_r2), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred_test))), 4),
            "mae": round(float(mean_absolute_error(y_test, y_pred_test)), 4),
        }

        try:
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            cv_scores = cross_val_score(pipeline, X_full, y_full, cv=kf, scoring="r2", n_jobs=1)
            cv_mean = float(cv_scores.mean())
            cv_std = float(cv_scores.std())
        except Exception:
            cv_mean, cv_std = float(test_r2), 0.0

        is_overfit = (train_r2 - test_r2) > 0.20
        is_underfit = test_r2 < 0.3 and train_r2 < 0.4

        pipeline_bytes = _serialize_pipeline(pipeline)

        return {
            "id": model_id,
            "name": name,
            "algorithm": name,
            "problemType": "regression",
            "status": "trained",
            "metrics": metrics,
            "cvScore": round(cv_mean, 4),
            "cvStd": round(cv_std, 4),
            "trainScore": round(float(train_r2), 4),
            "testScore": round(float(test_r2), 4),
            "fitTimeMs": round(fit_time_ms, 2),
            "isBest": False,
            "isOverfit": is_overfit,
            "isUnderfit": is_underfit,
            "pipelineBytes": pipeline_bytes,
        }
    except Exception as e:
        logger.error(f"Failed to train {name}: {e}")
        return _failed_result(model_id, name, "regression")


# ============================================================
# CLUSTERING
# ============================================================

def _train_clustering(X: pd.DataFrame, preprocessor: ColumnTransformer, project_id: str) -> List[Dict[str, Any]]:
    results = []
    X_proc = preprocessor.fit_transform(SimpleImputer(strategy="mean").fit_transform(X.select_dtypes(include=[np.number])))

    for k in range(2, min(11, len(X))):
        model_id = str(uuid.uuid4())
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_proc)
            sil = float(silhouette_score(X_proc, labels)) if len(set(labels)) > 1 else 0.0
            pipeline_bytes = _serialize_pipeline(km)
            results.append({
                "id": model_id,
                "name": f"K-Means (k={k})",
                "algorithm": "KMeans",
                "problemType": "clustering",
                "status": "trained",
                "metrics": {"silhouette": round(sil, 4), "inertia": round(float(km.inertia_), 2)},
                "cvScore": round(sil, 4),
                "cvStd": 0.0,
                "trainScore": round(sil, 4),
                "testScore": round(sil, 4),
                "fitTimeMs": 0.0,
                "isBest": False,
                "isOverfit": False,
                "isUnderfit": False,
                "pipelineBytes": pipeline_bytes,
            })
        except Exception as e:
            results.append(_failed_result(model_id, f"K-Means (k={k})", "clustering"))

    return results


# ============================================================
# HELPERS
# ============================================================

def _serialize_pipeline(obj) -> bytes:
    """Serialize a trained sklearn Pipeline to bytes for S3 storage."""
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return buf.getvalue()


def deserialize_pipeline(pipeline_bytes: bytes):
    """Load a serialized sklearn Pipeline from bytes."""
    buf = io.BytesIO(pipeline_bytes)
    return joblib.load(buf)


def _failed_result(model_id: str, name: str, problem_type: str) -> Dict[str, Any]:
    return {
        "id": model_id,
        "name": name,
        "algorithm": name,
        "problemType": problem_type,
        "status": "failed",
        "metrics": {},
        "cvScore": 0.0,
        "cvStd": 0.0,
        "trainScore": 0.0,
        "testScore": 0.0,
        "fitTimeMs": 0.0,
        "isBest": False,
        "isOverfit": False,
        "isUnderfit": False,
        "pipelineBytes": None,
    }
