"""
AutoSage Core Engine — ML Service
Trains production-ready ML pipelines using Scikit-Learn, LightGBM, XGBoost, and PyTorch Tabular MLP.

Key engineering guarantees:
1. ZERO data leakage: StandardScaler / Optuna CV fitted ONLY on X_train, never on full X.
2. Pipeline encapsulation: ALL preprocessing + model in a single sklearn.pipeline.Pipeline.
3. Real MLflow tracking: Logs params, CV/test metrics, and artifacts when MLFLOW_TRACKING_URI is reachable.
4. Real Optuna Bayesian HPO: Optional per-run Bayesian hyperparameter search for LightGBM, XGBoost, and PyTorch MLP.
"""

import uuid
import time
import logging
import io
import socket
from urllib.parse import urlparse
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, StratifiedKFold, KFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    r2_score, mean_squared_error, mean_absolute_error,
)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import lightgbm as lgb
import xgboost as xgb

from config import settings
from services import cache_service

logger = logging.getLogger(__name__)


def _dl_classes():
    """Import PyTorch tabular estimators lazily so minimal base installs skip torch unless DL is enabled."""
    try:
        from services.dl_service import PyTorchTabularClassifier, PyTorchTabularRegressor
        return PyTorchTabularClassifier, PyTorchTabularRegressor
    except ImportError:
        return None, None


# ============================================================
# MLFLOW TRACKING HELPER (Task 4.0)
# ============================================================

def _is_mlflow_available(uri: str) -> bool:
    if not uri:
        return False
    if uri.startswith(("file://", "sqlite://", "./", "/")):
        return True
    try:
        parsed = urlparse(uri)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except Exception:
        return False


def _log_model_to_mlflow(
    project_id: str,
    model_name: str,
    problem_type: str,
    metrics: Dict[str, float],
    params: Dict[str, Any],
    pipeline: Any,
) -> Optional[str]:
    uri = (settings.MLFLOW_TRACKING_URI or "").strip()
    if not _is_mlflow_available(uri):
        return None
    try:
        import mlflow
        import mlflow.sklearn

        if uri.startswith(("file:", "./", "/")):
            import os
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(uri)
        exp_name = settings.MLFLOW_EXPERIMENT_NAME or "autosage-automl"
        mlflow.set_experiment(f"{exp_name}-{project_id[:12]}" if project_id else exp_name)
        with mlflow.start_run(run_name=model_name) as active_run:
            clean_params = {
                str(k): (str(v) if not isinstance(v, (int, float, bool, str)) else v)
                for k, v in (params or {}).items()
            }
            clean_params["problem_type"] = problem_type
            clean_params["project_id"] = project_id
            mlflow.log_params(clean_params)
            for mk, mv in (metrics or {}).items():
                if isinstance(mv, (int, float)) and np.isfinite(mv):
                    mlflow.log_metric(str(mk), float(mv))
            try:
                mlflow.sklearn.log_model(pipeline, artifact_path="model")
            except Exception:
                pass
            return active_run.info.run_id
    except Exception as e:
        logger.debug(f"Non-fatal MLflow logging skipped: {e}")
        return None


# ============================================================
# OPTUNA HYPERPARAMETER SEARCH HELPERS (Task 4.0)
# ============================================================

def _bounded_range(search_space: Dict[str, Any], key: str, default_lo: float, default_hi: float, hard_lo: float, hard_hi: float, as_int: bool = False):
    raw = search_space.get(key)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            lo = max(hard_lo, min(hard_hi, float(raw[0])))
            hi = max(lo, min(hard_hi, float(raw[1])))
            return (int(lo), int(hi)) if as_int else (lo, hi)
        except (TypeError, ValueError):
            pass
    return (int(default_lo), int(default_hi)) if as_int else (default_lo, default_hi)


def _tune_classifier_with_optuna(
    name: str,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    n_trials: int,
    dl_epochs: int,
    custom_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = custom_config or {}
    ss = cfg.get("optuna_search_space") or {}
    n_est_rng = _bounded_range(ss, "n_estimators", 15, 80, 5, 300, as_int=True)
    lr_rng = _bounded_range(ss, "learning_rate", 0.03, 0.25, 0.005, 0.5)
    depth_rng = _bounded_range(ss, "max_depth", 3, 8, 2, 14, as_int=True)
    cw = "balanced" if cfg.get("class_weight_balanced") else None

    min_class_count = int(pd.Series(y_train).value_counts().min()) if len(y_train) > 0 else 0
    n_splits = max(2, min(cv_folds, min_class_count, len(X_train)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        if name == "LightGBM":
            est = lgb.LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", *n_est_rng),
                learning_rate=trial.suggest_float("learning_rate", *lr_rng, log=True),
                num_leaves=trial.suggest_int("num_leaves", 7, 48),
                max_depth=trial.suggest_int("max_depth", *depth_rng),
                class_weight=cw,
                random_state=42,
                verbosity=-1,
                force_row_wise=True,
                n_jobs=1,
            )
        elif name == "XGBoost":
            est = xgb.XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", *n_est_rng),
                learning_rate=trial.suggest_float("learning_rate", *lr_rng, log=True),
                max_depth=trial.suggest_int("max_depth", max(2, depth_rng[0]), min(12, depth_rng[1])),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
                n_jobs=1,
            )
        else:  # PyTorch Tabular MLP
            PyTorchTabularClassifier, _ = _dl_classes()
            if PyTorchTabularClassifier is None:
                raise RuntimeError("PyTorch not installed; install zedda-data[dl]")
            h1 = trial.suggest_categorical("h1", [32, 64, 96])
            h2 = trial.suggest_categorical("h2", [16, 32, 48])
            est = PyTorchTabularClassifier(
                hidden_dims=(h1, h2),
                dropout=trial.suggest_float("dropout", 0.05, 0.3),
                lr=trial.suggest_float("lr", 0.001, 0.01, log=True),
                epochs=max(5, min(dl_epochs, 15)),
                random_state=42,
            )
        pipe = Pipeline(steps=[("preprocessor", clone(preprocessor)), ("model", est)])
        scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=max(3, int(n_trials)), show_progress_bar=False)
    bp = study.best_params

    if name == "LightGBM":
        best_est = lgb.LGBMClassifier(
            n_estimators=bp["n_estimators"],
            learning_rate=bp["learning_rate"],
            num_leaves=bp["num_leaves"],
            max_depth=bp["max_depth"],
            class_weight=cw,
            random_state=42,
            verbosity=-1,
            force_row_wise=True,
            n_jobs=-1,
        )
    elif name == "XGBoost":
        best_est = xgb.XGBClassifier(
            n_estimators=bp["n_estimators"],
            learning_rate=bp["learning_rate"],
            max_depth=bp["max_depth"],
            subsample=bp["subsample"],
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
        )
    else:
        PyTorchTabularClassifier, _ = _dl_classes()
        if PyTorchTabularClassifier is None:
            raise RuntimeError("PyTorch not installed; install zedda-data[dl]")
        best_est = PyTorchTabularClassifier(
            hidden_dims=(bp["h1"], bp["h2"]),
            dropout=bp["dropout"],
            lr=bp["lr"],
            epochs=dl_epochs,
            random_state=42,
        )

    return best_est, {
        "enabled": True,
        "n_trials": len(study.trials),
        "best_cv_score": round(float(study.best_value), 4),
        "best_params": bp,
    }


def _tune_regressor_with_optuna(
    name: str,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    n_trials: int,
    dl_epochs: int,
    custom_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = custom_config or {}
    ss = cfg.get("optuna_search_space") or {}
    n_est_rng = _bounded_range(ss, "n_estimators", 15, 80, 5, 300, as_int=True)
    lr_rng = _bounded_range(ss, "learning_rate", 0.03, 0.25, 0.005, 0.5)
    depth_rng = _bounded_range(ss, "max_depth", 3, 8, 2, 14, as_int=True)

    n_splits = max(2, min(cv_folds, len(X_train)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        if name == "LightGBM":
            est = lgb.LGBMRegressor(
                n_estimators=trial.suggest_int("n_estimators", *n_est_rng),
                learning_rate=trial.suggest_float("learning_rate", *lr_rng, log=True),
                num_leaves=trial.suggest_int("num_leaves", 7, 48),
                max_depth=trial.suggest_int("max_depth", *depth_rng),
                random_state=42,
                verbosity=-1,
                n_jobs=1,
            )
        elif name == "XGBoost":
            est = xgb.XGBRegressor(
                n_estimators=trial.suggest_int("n_estimators", *n_est_rng),
                learning_rate=trial.suggest_float("learning_rate", *lr_rng, log=True),
                max_depth=trial.suggest_int("max_depth", max(2, depth_rng[0]), min(12, depth_rng[1])),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                random_state=42,
                verbosity=0,
                n_jobs=1,
            )
        else:
            _, PyTorchTabularRegressor = _dl_classes()
            if PyTorchTabularRegressor is None:
                raise RuntimeError("PyTorch not installed; install zedda-data[dl]")
            h1 = trial.suggest_categorical("h1", [32, 64, 96])
            h2 = trial.suggest_categorical("h2", [16, 32, 48])
            est = PyTorchTabularRegressor(
                hidden_dims=(h1, h2),
                dropout=trial.suggest_float("dropout", 0.05, 0.3),
                lr=trial.suggest_float("lr", 0.001, 0.01, log=True),
                epochs=max(5, min(dl_epochs, 15)),
                random_state=42,
            )
        pipe = Pipeline(steps=[("preprocessor", clone(preprocessor)), ("model", est)])
        scores = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2", n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=max(3, int(n_trials)), show_progress_bar=False)
    bp = study.best_params

    if name == "LightGBM":
        best_est = lgb.LGBMRegressor(
            n_estimators=bp["n_estimators"],
            learning_rate=bp["learning_rate"],
            num_leaves=bp["num_leaves"],
            max_depth=bp["max_depth"],
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
    elif name == "XGBoost":
        best_est = xgb.XGBRegressor(
            n_estimators=bp["n_estimators"],
            learning_rate=bp["learning_rate"],
            max_depth=bp["max_depth"],
            subsample=bp["subsample"],
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        )
    else:
        _, PyTorchTabularRegressor = _dl_classes()
        if PyTorchTabularRegressor is None:
            raise RuntimeError("PyTorch not installed; install zedda-data[dl]")
        best_est = PyTorchTabularRegressor(
            hidden_dims=(bp["h1"], bp["h2"]),
            dropout=bp["dropout"],
            lr=bp["lr"],
            epochs=dl_epochs,
            random_state=42,
        )

    return best_est, {
        "enabled": True,
        "n_trials": len(study.trials),
        "best_cv_score": round(float(study.best_value), 4),
        "best_params": bp,
    }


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
    enable_optuna: bool = False,
    optuna_trials: int = 8,
    custom_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run AutoML across multiple algorithms with leak-free cross-validation,
    optional Optuna HPO, and MLflow logging.
    """
    is_clustering = problem_type == "clustering"

    if not is_clustering and (not target_column or target_column not in df.columns):
        raise ValueError(f"Target column '{target_column}' not found in dataset")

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

    numeric_cols = df_model[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    X = df_model[feature_cols]
    y = None if is_clustering else df_model[target_column]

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

    sampled_from_rows = int(len(df_model))
    MAX_MODEL_ROWS = 10000
    was_sampled = sampled_from_rows > MAX_MODEL_ROWS
    if was_sampled:
        logger.info(f"Dataset has {sampled_from_rows} rows — sampling {MAX_MODEL_ROWS} rows for memory-safe AutoML.")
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
    sampled_rows = int(len(df_model))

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
                enable_optuna=enable_optuna,
                optuna_trials=optuna_trials,
                custom_config=custom_config,
            )
        elif problem_type == "regression":
            results = _train_regressors(
                X_train, X_test, y_train, y_test,
                preprocessor, cv_folds, project_id,
                include_neural_network=include_neural_network,
                dl_epochs=dl_epochs,
                enable_optuna=enable_optuna,
                optuna_trials=optuna_trials,
                custom_config=custom_config,
            )
        else:
            results = []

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

    mlflow_run_id = next((r.get("mlflowRunId") for r in results if r.get("isBest") and r.get("mlflowRunId")), None)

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
        "wasSampled": was_sampled,
        "sampledFromRows": sampled_from_rows,
        "sampledRows": sampled_rows,
    }


# ============================================================
# PREPROCESSOR BUILDER
# ============================================================
def _build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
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
        return ColumnTransformer(transformers=[
            ("fallback", SimpleImputer(strategy="mean"), slice(None)),
        ])

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _detect_framework(pipeline) -> str:
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    if type(model).__name__ in ("PyTorchTabularClassifier", "PyTorchTabularRegressor"):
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
    enable_optuna: bool = False,
    optuna_trials: int = 8,
    custom_config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:

    cfg = custom_config or {}
    cw = "balanced" if cfg.get("class_weight_balanced") else None
    lgbm_ov = dict(cfg.get("lgbm_params") or {})
    xgb_ov = dict(cfg.get("xgb_params") or {})
    mlp_dims = tuple(int(x) for x in (cfg.get("mlp_hidden_dims") or [64, 32]))
    mlp_drop = float(cfg.get("mlp_dropout")) if cfg.get("mlp_dropout") is not None else 0.15
    mlp_lr = float(cfg.get("mlp_learning_rate")) if cfg.get("mlp_learning_rate") is not None else 0.003

    n_classes = len(np.unique(y_train))
    is_binary = n_classes == 2
    avg_strategy = "binary" if is_binary else "macro"

    lgbm_kwargs = {
        "n_estimators": 25, "learning_rate": 0.1, "random_state": 42,
        "verbosity": -1, "force_row_wise": True, "n_jobs": -1, "class_weight": cw,
        **lgbm_ov,
    }
    xgb_kwargs = {
        "n_estimators": 25, "learning_rate": 0.1, "random_state": 42,
        "eval_metric": "logloss", "verbosity": 0, "n_jobs": -1,
        **xgb_ov,
    }

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42, C=1.0, class_weight=cw),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6, class_weight=cw),
        "Random Forest": RandomForestClassifier(n_estimators=25, random_state=42, n_jobs=-1, class_weight=cw),
        "LightGBM": lgb.LGBMClassifier(**lgbm_kwargs),
        "XGBoost": xgb.XGBClassifier(**xgb_kwargs),
    }
    if include_neural_network:
        PyTorchTabularClassifier, _ = _dl_classes()
        if PyTorchTabularClassifier is not None:
            candidates["PyTorch Tabular MLP"] = PyTorchTabularClassifier(
                hidden_dims=mlp_dims,
                dropout=mlp_drop,
                lr=mlp_lr,
                epochs=dl_epochs,
                random_state=42,
            )

    optuna_meta: Dict[str, Dict[str, Any]] = {}
    if enable_optuna:
        for tunable in ("LightGBM", "XGBoost", "PyTorch Tabular MLP"):
            if tunable in candidates:
                try:
                    best_est, meta = _tune_classifier_with_optuna(
                        tunable, preprocessor, X_train, y_train, cv_folds, optuna_trials, dl_epochs, custom_config=cfg
                    )
                    candidates[tunable] = best_est
                    optuna_meta[tunable] = meta
                except Exception as e:
                    logger.warning(f"Optuna tuning skipped for {tunable}: {e}")

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", estimator),
        ])
        result = _evaluate_classifier(
            name, pipeline, X_train, X_test, y_train, y_test,
            cv_folds, is_binary, avg_strategy, project_id,
            optuna_info=optuna_meta.get(name),
            custom_config=cfg,
        )
        results.append(result)

    return results


def _extract_applied_params(
    name: str,
    fitted_model: Any,
    cv_folds: int,
    optuna_info: Optional[Dict[str, Any]],
    cfg: Dict[str, Any],
    *,
    is_binary: bool = False,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Build persisted parameter metadata across classifiers and regressors uniformly."""
    base = optuna_info.get("best_params", {}) if optuna_info else {"cv_folds": cv_folds}
    extra: Dict[str, Any] = {}
    if type(fitted_model).__name__ in ("PyTorchTabularClassifier", "PyTorchTabularRegressor"):
        extra = {
            "hidden_dims": list(getattr(fitted_model, "hidden_dims", [])),
            "dropout": getattr(fitted_model, "dropout", None),
            "lr": getattr(fitted_model, "lr", None),
        }
    elif name == "LightGBM" and cfg.get("lgbm_params") and not optuna_info:
        extra = dict(cfg["lgbm_params"])
    elif name == "XGBoost" and cfg.get("xgb_params") and not optuna_info:
        extra = dict(cfg["xgb_params"])
    if is_binary and threshold is not None:
        extra["decision_threshold"] = float(threshold)
    if cfg.get("class_weight_balanced"):
        extra["class_weight_balanced"] = True
    return {**base, **extra}


def _evaluate_classifier(
    name, pipeline, X_train, X_test, y_train, y_test,
    cv_folds, is_binary, avg_strategy, project_id="",
    optuna_info: Optional[Dict[str, Any]] = None,
    custom_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model_id = str(uuid.uuid4())
    cfg = custom_config or {}
    threshold = cfg.get("decision_threshold")
    label_map = cfg.get("label_map")
    try:
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_time_ms = (time.time() - t0) * 1000

        if is_binary and threshold is not None and hasattr(pipeline, "predict_proba"):
            proba_train = pipeline.predict_proba(X_train)[:, 1]
            y_pred_train = (proba_train >= float(threshold)).astype(int)
            proba_test = pipeline.predict_proba(X_test)[:, 1]
            y_pred_test = (proba_test >= float(threshold)).astype(int)
        else:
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

        min_class_count = int(pd.Series(y_train).value_counts().min()) if len(y_train) > 0 else 0
        n_splits = min(cv_folds, min_class_count, len(X_train))
        evaluated_folds = 0
        if n_splits >= 2:
            try:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                if is_binary and threshold is not None and hasattr(pipeline, "predict_proba"):
                    oof_proba = cross_val_predict(
                        clone(pipeline), X_train, y_train, cv=skf, method="predict_proba", n_jobs=1
                    )[:, 1]
                    oof_preds = (oof_proba >= float(threshold)).astype(int)
                    cv_mean = float(accuracy_score(y_train, oof_preds))
                    fold_accs = [
                        float(accuracy_score(y_train.iloc[val_idx], oof_preds[val_idx]))
                        for _, val_idx in skf.split(X_train, y_train)
                    ]
                    cv_std = float(np.std(fold_accs)) if fold_accs else 0.0
                else:
                    cv_scores = cross_val_score(clone(pipeline), X_train, y_train, cv=skf, scoring="accuracy", n_jobs=1)
                    cv_mean = float(cv_scores.mean())
                    cv_std = float(cv_scores.std())
                if np.isfinite(cv_mean) and np.isfinite(cv_std):
                    evaluated_folds = n_splits
            except Exception:
                cv_mean, cv_std = float(test_acc), 0.0
        else:
            cv_mean, cv_std = float(test_acc), 0.0

        is_overfit = (train_acc - test_acc) > 0.15
        is_underfit = test_acc < 0.55 and train_acc < 0.65

        pipeline_bytes = _serialize_pipeline(pipeline)
        fitted_model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
        training_history = getattr(fitted_model, "history_", None)

        applied_params = _extract_applied_params(
            name, fitted_model, cv_folds, optuna_info, cfg, is_binary=is_binary, threshold=threshold,
        )
        applied_params["cv_folds_evaluated"] = evaluated_folds
        mlflow_run_id = _log_model_to_mlflow(
            project_id, name, "classification", {**metrics, "cv_score": round(cv_mean, 4)}, applied_params, pipeline
        )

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
            "optunaParams": optuna_info,
            "params": applied_params,
            "decisionThreshold": float(threshold) if (is_binary and threshold is not None) else None,
            "labelMap": label_map if is_binary or label_map else None,
            "mlflowRunId": mlflow_run_id,
            "pipelineBytes": pipeline_bytes,
        }
    except Exception as e:
        logger.error(f"Failed to train {name}: {e}")
        return _failed_result(model_id, name, "classification")


def _train_regressors(
    X_train, X_test, y_train, y_test,
    preprocessor, cv_folds, project_id,
    include_neural_network: bool = True,
    dl_epochs: int = 20,
    enable_optuna: bool = False,
    optuna_trials: int = 8,
    custom_config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:

    cfg = custom_config or {}
    lgbm_ov = dict(cfg.get("lgbm_params") or {})
    xgb_ov = dict(cfg.get("xgb_params") or {})
    mlp_dims = tuple(int(x) for x in (cfg.get("mlp_hidden_dims") or [64, 32]))
    mlp_drop = float(cfg.get("mlp_dropout")) if cfg.get("mlp_dropout") is not None else 0.15
    mlp_lr = float(cfg.get("mlp_learning_rate")) if cfg.get("mlp_learning_rate") is not None else 0.003

    lgbm_kwargs = {
        "n_estimators": 25, "learning_rate": 0.1, "random_state": 42, "verbosity": -1, "n_jobs": -1,
        **lgbm_ov,
    }
    xgb_kwargs = {
        "n_estimators": 25, "learning_rate": 0.1, "random_state": 42, "verbosity": 0, "n_jobs": -1,
        **xgb_ov,
    }

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1, max_iter=1000),
        "Random Forest": RandomForestRegressor(n_estimators=25, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(**lgbm_kwargs),
        "XGBoost": xgb.XGBRegressor(**xgb_kwargs),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=6),
    }
    if include_neural_network:
        _, PyTorchTabularRegressor = _dl_classes()
        if PyTorchTabularRegressor is not None:
            candidates["PyTorch Tabular MLP"] = PyTorchTabularRegressor(
                hidden_dims=mlp_dims,
                dropout=mlp_drop,
                lr=mlp_lr,
                epochs=dl_epochs,
                random_state=42,
            )

    optuna_meta: Dict[str, Dict[str, Any]] = {}
    if enable_optuna:
        for tunable in ("LightGBM", "XGBoost", "PyTorch Tabular MLP"):
            if tunable in candidates:
                try:
                    best_est, meta = _tune_regressor_with_optuna(
                        tunable, preprocessor, X_train, y_train, cv_folds, optuna_trials, dl_epochs, custom_config=cfg
                    )
                    candidates[tunable] = best_est
                    optuna_meta[tunable] = meta
                except Exception as e:
                    logger.warning(f"Optuna tuning skipped for {tunable}: {e}")

    results = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", estimator),
        ])
        result = _evaluate_regressor(
            name, pipeline, X_train, X_test, y_train, y_test, cv_folds, project_id,
            optuna_info=optuna_meta.get(name),
            custom_config=cfg,
        )
        results.append(result)

    return results


def _evaluate_regressor(
    name, pipeline, X_train, X_test, y_train, y_test, cv_folds, project_id="",
    optuna_info: Optional[Dict[str, Any]] = None,
    custom_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model_id = str(uuid.uuid4())
    cfg = custom_config or {}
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
        evaluated_folds = 0
        if n_splits >= 2:
            try:
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                cv_scores = cross_val_score(clone(pipeline), X_train, y_train, cv=kf, scoring="r2", n_jobs=1)
                cv_mean = float(cv_scores.mean())
                cv_std = float(cv_scores.std())
                if np.isfinite(cv_mean) and np.isfinite(cv_std):
                    evaluated_folds = n_splits
            except Exception:
                cv_mean, cv_std = float(test_r2), 0.0
        else:
            cv_mean, cv_std = float(test_r2), 0.0

        is_overfit = (train_r2 - test_r2) > 0.20
        is_underfit = test_r2 < 0.3 and train_r2 < 0.4

        pipeline_bytes = _serialize_pipeline(pipeline)
        fitted_model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
        training_history = getattr(fitted_model, "history_", None)

        applied_params = _extract_applied_params(name, fitted_model, cv_folds, optuna_info, cfg)
        applied_params["cv_folds_evaluated"] = evaluated_folds
        mlflow_run_id = _log_model_to_mlflow(
            project_id, name, "regression", {**metrics, "cv_score": round(cv_mean, 4)}, applied_params, pipeline
        )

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
            "optunaParams": optuna_info,
            "params": applied_params,
            "mlflowRunId": mlflow_run_id,
            "pipelineBytes": pipeline_bytes,
        }
    except Exception as e:
        logger.error(f"Failed to train {name}: {e}")
        return _failed_result(model_id, name, "regression")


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
            metrics = {"silhouette": round(sil, 4), "inertia": round(float(km.inertia_), 2)}
            mlflow_run_id = _log_model_to_mlflow(project_id, f"K-Means (k={k})", "clustering", metrics, {"n_clusters": k}, pipeline)
            results.append({
                "id": model_id,
                "name": f"K-Means (k={k})",
                "algorithm": "KMeans",
                "problemType": "clustering",
                "status": "trained",
                "metrics": metrics,
                "cvScore": round(sil, 4),
                "cvStd": 0.0,
                "trainScore": round(sil, 4),
                "testScore": round(sil, 4),
                "fitTimeMs": round(fit_time_ms, 2),
                "isBest": False,
                "isOverfit": False,
                "isUnderfit": False,
                "mlflowRunId": mlflow_run_id,
                "pipelineBytes": pipeline_bytes,
            })
        except Exception as e:
            logger.error(f"Clustering k={k} failed: {e}")
            results.append(_failed_result(model_id, f"K-Means (k={k})", "clustering"))

    return results


def _serialize_pipeline(obj) -> bytes:
    from services.artifact_security import sign_artifact_bytes

    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=3)
    return sign_artifact_bytes(buf.getvalue())


def deserialize_pipeline(pipeline_bytes: bytes):
    from services.artifact_security import verify_artifact_bytes

    verified_bytes = verify_artifact_bytes(pipeline_bytes)
    buf = io.BytesIO(verified_bytes)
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
