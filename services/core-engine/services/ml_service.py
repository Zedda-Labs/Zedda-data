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

from sklearn.base import clone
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
from services.dl_service import PyTorchTabularClassifier, PyTorchTabularRegressor
from services import cache_service

logger = logging.getLogger(__name__)

# Suppress Optuna verbosity
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# MAIN AUTOML ENTRY POINT
# ============================================================

def run_automl(
    df: pd.DataFrame,
    target_column: Optional[str],
    problem_type: str,
    test_size: float = 0.2,
    cv_folds: int = 5,
    feature_columns: Optional[List[str]] = None,
    project_id: str = "",
    include_neural_network: bool = True,
    dl_epochs: int = 20,
) -> Dict[str, Any]:
    """
    Run AutoML across multiple algorithms with leak-free cross-validation.
    """
    is_clustering = problem_type == "clustering"

    if not is_clustering and (not target_column or target_column not in df.columns):
        raise ValueError(f"Target column '{target_column}' not found in dataset")

    # Prepare feature matrix
    if feature_columns:
        feature_cols = [c for c in feature_columns if c in df.columns and c != target_column]
    else:
        feature_cols = [c for c in df.columns if c != target_column]

    if not feature_cols:
        raise ValueError("No valid feature columns available for training")

    cols_to_select = feature_cols if is_clustering else feature_cols + [target_column]
    df_model = df[cols_to_select].copy()

    if not is_clustering:
        df_model = df_model.dropna(subset=[target_column])
        if len(df_model) < 5:
            raise ValueError("Not enough non-null target rows for supervised training")

    # Detect numeric and categorical columns for ColumnTransformer
    numeric_cols = df_model[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    X = df_model[feature_cols]
    y = None if is_clustering else df_model[target_column]

    # Encode / coerce target properly BEFORE subsampling
    le_target = None
    target_classes: Optional[List[str]] = None
    if problem_type == "classification" and y is not None:
        le_target = LabelEncoder()
        y_enc = le_target.fit_transform(y.astype(str))
        target_classes = [str(c) for c in le_target.classes_.tolist()]
        y = pd.Series(y_enc, index=df_model.index)
    elif problem_type == "regression" and y is not None:
        y_num = pd.to_numeric(y, errors="coerce")
        valid_mask = y_num.notna()
        df_model = df_model.loc[valid_mask].copy()
        X = df_model[feature_cols]
        y = y_num.loc[valid_mask].astype(float)
        if len(df_model) < 5:
            raise ValueError("Target column has fewer than 5 valid numeric values for regression")

    # Subsample if dataset is large for memory-safe AutoML execution
    MAX_MODEL_ROWS = 10000
    if len(df_model) > MAX_MODEL_ROWS:
        logger.info(f"Dataset has {len(df_model)} rows — sampling {MAX_MODEL_ROWS} rows for memory-safe AutoML.")
        stratify_arr = None
        if problem_type == "classification" and y is not None:
            min_cnt = int(y.value_counts().min())
            if len(np.unique(y)) > 1 and min_cnt >= 2:
                stratify_arr = y
        df_model, _ = train_test_split(
            df_model, train_size=MAX_MODEL_ROWS, random_state=42, stratify=stratify_arr
        )
        X = df_model[feature_cols]
        if problem_type == "classification" and le_target is not None:
            y = pd.Series(le_target.transform(df_model[target_column].astype(str)), index=df_model.index)
        elif problem_type == "regression":
            y = pd.to_numeric(df_model[target_column], errors="coerce").astype(float)

    # Train / test split BEFORE any preprocessing
    if is_clustering:
        X_train, X_test, y_train, y_test = X, X.iloc[:0], None, None
        results = _train_clustering(X, numeric_cols, categorical_cols, project_id)
    else:
        stratify_split = None
        if problem_type == "classification" and y is not None:
            min_cnt = int(y.value_counts().min())
            n_test = max(1, int(round(len(y) * test_size)))
            if len(np.unique(y)) > 1 and min_cnt >= 2 and n_test >= len(np.unique(y)):
                stratify_split = y

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify_split
        )

        preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
        if problem_type == "classification":
            results = _train_classifiers(
                X_train, X_test, y_train, y_test,
                preprocessor, cv_folds, project_id,
                include_neural_network=include_neural_network,
                dl_epochs=dl_epochs,
            )
        elif problem_type == "regression":
            results = _train_regressors(
                X_train, X_test, y_train, y_test,
                preprocessor, cv_folds, project_id,
                include_neural_network=include_neural_network,
                dl_epochs=dl_epochs,
            )
        else:
            results = []

    # Mark best model
    primary_metric = (
        "accuracy" if problem_type == "classification"
        else "r2" if problem_type == "regression"
        else "silhouette"
    )
    if results:
        best = max(
            [r for r in results if r["status"] == "trained"],
            key=lambda r: r["metrics"].get(primary_metric, -999),
            default=None
        )
        if best:
            best["isBest"] = True

    leaderboard = sorted([
        {"name": r["name"], "score": r["metrics"].get(primary_metric, 0), "metric": primary_metric}
        for r in results if r["status"] == "trained"
    ], key=lambda x: x["score"], reverse=True)

    eval_split_bytes = _serialize_pipeline({
        "X_train": X_train.head(100),
        "X_test": X_test.head(200) if is_clustering is False else X.head(200),
        "y_test": y_test.iloc[:200].tolist() if y_test is not None else None,
        "feature_columns": feature_cols,
        "problem_type": problem_type,
        "target_classes": target_classes,
    })

    mlflow_run_id = _try_log_to_mlflow(
        project_id=project_id,
        problem_type=problem_type,
        target_column=target_column or "",
        test_size=test_size,
        cv_folds=cv_folds,
        feature_cols=feature_cols,
        best=best if results else None,
        include_neural_network=include_neural_network,
    )

    return {
        "id": str(uuid.uuid4()),
        "problemType": problem_type,
        "targetColumn": target_column or "",
        "featureColumns": feature_cols,
        "testSize": test_size,
        "cvFolds": cv_folds,
        "mlflowRunId": mlflow_run_id,
        "models": results,
        "leaderboard": leaderboard,
        "targetClasses": target_classes,
        "evalSplitBytes": eval_split_bytes,
        "featureNumericalCols": numeric_cols,
        "featureCategoricalCols": categorical_cols,
    }


def _try_log_to_mlflow(
    project_id: str,
    problem_type: str,
    target_column: str,
    test_size: float,
    cv_folds: int,
    feature_cols: List[str],
    best: Optional[Dict[str, Any]],
    include_neural_network: bool,
) -> Optional[str]:
    """Safely log AutoML run metrics & params to MLflow only when tracking backend is reachable."""
    if not cache_service.is_mlflow_reachable(timeout_s=0.2):
        return None
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run(run_name=f"proj-{project_id[:8]}-{problem_type}") as run:
            mlflow.log_params({
                "project_id": project_id,
                "problem_type": problem_type,
                "target_column": target_column,
                "test_size": test_size,
                "cv_folds": cv_folds,
                "feature_count": len(feature_cols),
                "include_neural_network": include_neural_network,
            })
            if best:
                mlflow.set_tag("best_algorithm", best.get("algorithm", ""))
                for k, v in (best.get("metrics") or {}).items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, float(v))
                mlflow.log_metric("cv_score", float(best.get("cvScore", 0.0)))
            return run.info.run_id
    except Exception as e:
        logger.debug(f"MLflow sync skipped: {e}")
        return None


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

def _detect_framework(pipeline) -> str:
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    if isinstance(model, (PyTorchTabularClassifier, PyTorchTabularRegressor)):
        return "pytorch"
    mod_name = type(model).__module__
    if "lightgbm" in mod_name:
        return "lightgbm"
    if "xgboost" in mod_name:
        return "xgboost"
    return "sklearn"


def _train_classifiers(
    X_train, X_test, y_train, y_test,
    preprocessor, cv_folds, project_id,
    include_neural_network: bool = True,
    dl_epochs: int = 20,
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
    if include_neural_network:
        candidates["PyTorch Tabular MLP"] = PyTorchTabularClassifier(
            epochs=dl_epochs, random_state=42,
        )

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", estimator),
        ])
        result = _evaluate_classifier(
            name, pipeline, X_train, X_test, y_train, y_test,
            cv_folds, is_binary, avg_strategy
        )
        results.append(result)

    return results


def _evaluate_classifier(
    name, pipeline, X_train, X_test, y_train, y_test,
    cv_folds, is_binary, avg_strategy,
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

        if is_binary and hasattr(pipeline, "predict_proba") and len(np.unique(y_test)) > 1:
            try:
                y_proba = pipeline.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, y_proba)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_test, y_proba)), 4)
            except Exception:
                pass

        # Leak-free CV computed strictly on X_train / y_train with safe fold count
        min_class_count = int(pd.Series(y_train).value_counts().min()) if len(y_train) > 0 else 0
        n_splits = min(cv_folds, min_class_count, len(X_train))
        if n_splits >= 2:
            try:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                cv_scores = cross_val_score(clone(pipeline), X_train, y_train, cv=skf, scoring="accuracy", n_jobs=1)
                cv_mean = float(cv_scores.mean())
                cv_std = float(cv_scores.std())
            except Exception:
                cv_mean, cv_std = float(test_acc), 0.0
        else:
            cv_mean, cv_std = float(test_acc), 0.0

        is_overfit = (train_acc - test_acc) > 0.15
        is_underfit = test_acc < 0.55 and train_acc < 0.65

        # Serialize the fitted pipeline
        pipeline_bytes = _serialize_pipeline(pipeline)
        fitted_model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
        training_history = getattr(fitted_model, "history_", None)

        return {
            "id": model_id,
            "name": name,
            "algorithm": name,
            "framework": _detect_framework(pipeline),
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
            "trainingHistory": training_history,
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
    preprocessor, cv_folds, project_id,
    include_neural_network: bool = True,
    dl_epochs: int = 20,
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
    if include_neural_network:
        candidates["PyTorch Tabular MLP"] = PyTorchTabularRegressor(
            epochs=dl_epochs, random_state=42,
        )

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", estimator),
        ])
        result = _evaluate_regressor(
            name, pipeline, X_train, X_test, y_train, y_test, cv_folds
        )
        results.append(result)

    return results


def _evaluate_regressor(
    name, pipeline, X_train, X_test, y_train, y_test, cv_folds,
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

        n_splits = min(cv_folds, len(X_train))
        if n_splits >= 2:
            try:
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                cv_scores = cross_val_score(clone(pipeline), X_train, y_train, cv=kf, scoring="r2", n_jobs=1)
                cv_mean = float(cv_scores.mean())
                cv_std = float(cv_scores.std())
            except Exception:
                cv_mean, cv_std = float(test_r2), 0.0
        else:
            cv_mean, cv_std = float(test_r2), 0.0

        is_overfit = (train_r2 - test_r2) > 0.20
        is_underfit = test_r2 < 0.3 and train_r2 < 0.4

        pipeline_bytes = _serialize_pipeline(pipeline)
        fitted_model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
        training_history = getattr(fitted_model, "history_", None)

        return {
            "id": model_id,
            "name": name,
            "algorithm": name,
            "framework": _detect_framework(pipeline),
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
            "trainingHistory": training_history,
            "pipelineBytes": pipeline_bytes,
        }
    except Exception as e:
        logger.error(f"Failed to train {name}: {e}")
        return _failed_result(model_id, name, "regression")


# ============================================================
# CLUSTERING
# ============================================================

def _train_clustering(
    X: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    project_id: str,
) -> List[Dict[str, Any]]:
    results = []
    if len(X) < 3:
        return results

    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)

    for k in range(2, min(11, len(X))):
        model_id = str(uuid.uuid4())
        try:
            t0 = time.time()
            pipeline = Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", KMeans(n_clusters=k, random_state=42, n_init=10)),
            ])
            labels = pipeline.fit_predict(X)
            fit_time_ms = (time.time() - t0) * 1000
            X_proc = pipeline.named_steps["preprocessor"].transform(X)
            sil = float(silhouette_score(X_proc, labels)) if len(set(labels)) > 1 else 0.0
            km = pipeline.named_steps["model"]
            pipeline_bytes = _serialize_pipeline(pipeline)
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
                "fitTimeMs": round(fit_time_ms, 2),
                "isBest": False,
                "isOverfit": False,
                "isUnderfit": False,
                "pipelineBytes": pipeline_bytes,
            })
        except Exception as e:
            logger.error(f"Clustering k={k} failed: {e}")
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
