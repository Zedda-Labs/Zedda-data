from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class _DictAccessMixin:
    """Allows dataclass instances to support both attribute and dict-like key lookups for backwards compatibility."""

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def keys(self):
        return self.__dict__.keys()


@dataclass
class BoundingBox(_DictAccessMixin):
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
class PredictionResult(_DictAccessMixin):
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
    source: str = "remote"
    telemetry_queued: bool = False
    feature_cache_hit: Optional[bool] = None
    feature_lookup_ms: Optional[float] = None
    hydrated_features_count: int = 0
    feature_backend: Optional[str] = None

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
            source=str(data.get("source") or "remote"),
            telemetry_queued=bool(data.get("telemetry_queued", False)),
            feature_cache_hit=data.get("feature_cache_hit"),
            feature_lookup_ms=float(data["feature_lookup_ms"]) if data.get("feature_lookup_ms") is not None else None,
            hydrated_features_count=int(data.get("hydrated_features_count", 0) or 0),
            feature_backend=data.get("feature_backend"),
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


@dataclass
class PipelineStepResult:
    id: str
    step_name: str
    execution_order: int = 0
    status: str = "completed"
    cache_key: Optional[str] = None
    cache_hit: bool = False
    duration_ms: float = 0.0
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    upstream_step_ids: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineStepResult":
        return cls(
            id=data.get("id", ""),
            step_name=data.get("step_name", ""),
            execution_order=int(data.get("execution_order", 0) or 0),
            status=data.get("status", "completed"),
            cache_key=data.get("cache_key"),
            cache_hit=bool(data.get("cache_hit", False)),
            duration_ms=float(data.get("duration_ms", 0.0) or 0.0),
            inputs=data.get("inputs") or {},
            outputs=data.get("outputs") or {},
            upstream_step_ids=list(data.get("upstream_step_ids") or []),
        )


@dataclass
class PipelineExecutionResult:
    run_id: str
    project_id: str
    name: str
    status: str
    duration_ms: float = 0.0
    cache_enabled: bool = True
    steps: List[PipelineStepResult] = field(default_factory=list)
    output: Any = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], output: Any = None) -> "PipelineExecutionResult":
        return cls(
            run_id=data.get("id", ""),
            project_id=data.get("project_id", ""),
            name=data.get("name", ""),
            status=data.get("status", "completed"),
            duration_ms=float(data.get("duration_ms", 0.0) or 0.0),
            cache_enabled=bool(data.get("cache_enabled", True)),
            steps=[PipelineStepResult.from_dict(s) for s in (data.get("steps") or [])],
            output=output,
            raw=data,
        )


@dataclass
class BatchPredictionItem(_DictAccessMixin):
    index: int
    prediction_id: str
    prediction: Any
    probability: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BatchPredictionItem":
        return cls(
            index=int(data.get("index", 0) or 0),
            prediction_id=data.get("prediction_id", ""),
            prediction=data.get("prediction"),
            probability=data.get("probability"),
            probabilities=data.get("probabilities"),
        )


@dataclass
class BatchPredictionResult(_DictAccessMixin):
    deployment_id: str
    model_version: str
    stage: str
    count: int
    batch_latency_ms: float
    per_item_latency_ms: float
    predictions: List[BatchPredictionItem] = field(default_factory=list)
    timestamp: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BatchPredictionResult":
        return cls(
            deployment_id=data.get("deployment_id", ""),
            model_version=data.get("model_version", ""),
            stage=data.get("stage", "production"),
            count=int(data.get("count", 0) or 0),
            batch_latency_ms=float(data.get("batch_latency_ms", 0.0) or 0.0),
            per_item_latency_ms=float(data.get("per_item_latency_ms", 0.0) or 0.0),
            predictions=[BatchPredictionItem.from_dict(p) for p in (data.get("predictions") or [])],
            timestamp=data.get("timestamp"),
        )
