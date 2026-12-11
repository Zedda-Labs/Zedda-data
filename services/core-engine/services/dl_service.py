"""
AutoSage Core Engine — PyTorch Tabular Deep Learning Service
Provides scikit-learn compatible PyTorch Tabular MLP estimators so Neural Networks integrate
cleanly into ColumnTransformer Pipelines, CV, Permutation Importance, Registry, and Serving.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class TabularMLPNet(nn.Module):
    """Residual-friendly Multi-Layer Perceptron using LayerNorm (safe for batch_size >= 1)."""

    def __init__(self, in_features: int, out_features: int, hidden_dims: Tuple[int, ...] = (64, 32), dropout: float = 0.15):
        super().__init__()
        layers: List[nn.Module] = []
        cur = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = h
        layers.append(nn.Linear(cur, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BasePyTorchTabular(BaseEstimator):
    """Shared training/serialization mechanics for PyTorch Tabular Classifiers & Regressors."""

    def __init__(
        self,
        task: str = "classification",
        hidden_dims: Tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
        lr: float = 0.003,
        epochs: int = 20,
        batch_size: int = 32,
        random_state: int = 42,
    ):
        self.task = task
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def _fit_impl(self, X, y):
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))

        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        self.n_features_in_ = X_arr.shape[1]

        if self.task == "classification":
            y_raw = np.asarray(y)
            classes, y_idx = np.unique(y_raw, return_inverse=True)
            self.classes_ = classes
            y_arr = y_idx.astype(np.int64)
            out_dim = max(2, len(classes))
        else:
            y_arr = np.asarray(y, dtype=np.float32)
            out_dim = 1

        # Validation holdout when sample size suffices to capture real learning curve
        X_tr, X_val, y_tr, y_val = X_arr, None, y_arr, None
        if len(X_arr) >= 24:
            strat = y_arr if self.task == "classification" and np.min(np.bincount(y_arr)) >= 2 else None
            try:
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_arr, y_arr, test_size=0.15, random_state=int(self.random_state), stratify=strat
                )
            except Exception:
                X_tr, X_val, y_tr, y_val = X_arr, None, y_arr, None

        model = TabularMLPNet(
            in_features=self.n_features_in_,
            out_features=out_dim,
            hidden_dims=tuple(self.hidden_dims),
            dropout=float(self.dropout),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(self.lr), weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss() if self.task == "classification" else nn.MSELoss()

        ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        bs = max(2, min(int(self.batch_size), len(X_tr)))
        loader = DataLoader(ds, batch_size=bs, shuffle=True)

        history: List[Dict[str, Any]] = []
        n_epochs = max(3, min(int(self.epochs), 100))

        for epoch in range(1, n_epochs + 1):
            model.train()
            running_loss = 0.0
            total_items = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                out = model(xb)
                if self.task == "classification":
                    loss = criterion(out, yb)
                else:
                    loss = criterion(out.squeeze(-1), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                running_loss += float(loss.item()) * len(xb)
                total_items += len(xb)

            train_loss = running_loss / max(total_items, 1)
            point: Dict[str, Any] = {"epoch": epoch, "train_loss": round(train_loss, 5)}

            if X_val is not None and len(X_val) > 0:
                model.eval()
                with torch.no_grad():
                    xv = torch.from_numpy(X_val)
                    yv = torch.from_numpy(y_val)
                    ov = model(xv)
                    if self.task == "classification":
                        v_loss = float(criterion(ov, yv).item())
                        preds = ov.argmax(dim=1).numpy()
                        v_metric = float(accuracy_score(y_val, preds))
                    else:
                        preds = ov.squeeze(-1).numpy()
                        v_loss = float(criterion(ov.squeeze(-1), yv).item())
                        v_metric = float(r2_score(y_val, preds)) if len(y_val) > 1 else 0.0
                point["val_loss"] = round(v_loss, 5)
                point["val_metric"] = round(v_metric, 4)

            history.append(point)

        model.eval()
        self.model_ = model.cpu()
        self.history_ = history
        return self

    def _raw_logits(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        self.model_.eval()
        with torch.no_grad():
            return self.model_(torch.from_numpy(X_arr)).numpy()


class PyTorchTabularClassifier(ClassifierMixin, _BasePyTorchTabular):
    """Scikit-learn ClassifierMixin wrapper around PyTorch TabularMLPNet."""

    def __init__(
        self,
        hidden_dims: Tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
        lr: float = 0.003,
        epochs: int = 20,
        batch_size: int = 32,
        random_state: int = 42,
    ):
        super().__init__(
            task="classification",
            hidden_dims=hidden_dims,
            dropout=dropout,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            random_state=random_state,
        )

    def fit(self, X, y):
        return self._fit_impl(X, y)

    def predict_proba(self, X) -> np.ndarray:
        logits = self._raw_logits(X)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return probs[:, :len(self.classes_)]

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


class PyTorchTabularRegressor(RegressorMixin, _BasePyTorchTabular):
    """Scikit-learn RegressorMixin wrapper around PyTorch TabularMLPNet."""

    def __init__(
        self,
        hidden_dims: Tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
        lr: float = 0.003,
        epochs: int = 20,
        batch_size: int = 32,
        random_state: int = 42,
    ):
        super().__init__(
            task="regression",
            hidden_dims=hidden_dims,
            dropout=dropout,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            random_state=random_state,
        )

    def fit(self, X, y):
        return self._fit_impl(X, y)

    def predict(self, X) -> np.ndarray:
        logits = self._raw_logits(X)
        return logits.reshape(-1)
