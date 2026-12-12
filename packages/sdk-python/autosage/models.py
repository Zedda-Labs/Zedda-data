from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BoundingBox:
    label: str
    confidence: float
    bbox: List[float]
    bbox_norm: Optional[List[float]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoundingBox":
        return cls(
            label=str(data.get("label", "")),
            confidence=float(data.get("confidence", 0.0) or 0.0),
            bbox=[float(x) for x in data.get("bbox", [])],
            bbox_norm=[float(x) for x in data["bbox_norm"]] if data.get("bbox_norm") else None,
        )


@dataclass
class PredictionResult:
    deployment_id: str
    prediction: Any
    prediction_id: Optional[str] = None
    probability: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    boxes: List[BoundingBox] = field(default_factory=list)
    image_size: Optional[List[int]] = None
    model_version: Optional[str] = None
    stage: Optional[str] = None
    latency_ms: float = 0.0
    timestamp: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionResult":
        raw_boxes = data.get("boxes") or []
        return cls(
            deployment_id=data.get("deployment_id", ""),
            prediction=data.get("prediction"),
            prediction_id=data.get("prediction_id"),
            probability=data.get("probability"),
            probabilities=data.get("probabilities"),
            boxes=[BoundingBox.from_dict(b) for b in raw_boxes],
            image_size=data.get("image_size"),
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
