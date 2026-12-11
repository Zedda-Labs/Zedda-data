from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PredictionResult:
    deployment_id: str
    prediction: Any
    prediction_id: Optional[str] = None
    probability: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    model_version: Optional[str] = None
    stage: Optional[str] = None
    latency_ms: float = 0.0
    timestamp: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionResult":
        return cls(
            deployment_id=data.get("deployment_id", ""),
            prediction=data.get("prediction"),
            prediction_id=data.get("prediction_id"),
            probability=data.get("probability"),
            probabilities=data.get("probabilities"),
            model_version=data.get("model_version"),
            stage=data.get("stage"),
            latency_ms=float(data.get("latency_ms", 0.0) or 0.0),
            timestamp=data.get("timestamp"),
        )


@dataclass
class EpochMetric:
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    val_metric: Optional[float] = None


@dataclass
class RegistrySummary:
    registered_models: List[Dict[str, Any]] = field(default_factory=list)
    audit_logs: List[Dict[str, Any]] = field(default_factory=list)
    feedback_summary: Dict[str, Any] = field(default_factory=dict)
