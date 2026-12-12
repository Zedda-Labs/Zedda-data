"""
AutoSage Core Engine — Pydantic Request/Response Schemas
Used by FastAPI routes for request validation and response serialization.
"""

from pydantic import BaseModel, ConfigDict, EmailStr, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


# ============================================================
# AUTH
# ============================================================

class UserRegisterRequest(BaseModel):
    email: EmailStr
    name: Optional[str] = None
    password: str = Field(..., min_length=8)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str


# ============================================================
# PROJECT
# ============================================================

class ProjectCreateRequest(BaseModel):
    id: Optional[str] = Field(default=None, max_length=128)
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None


class ProjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = None
    current_stage: Optional[str] = Field(default=None, max_length=50)


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    current_stage: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================
# DATASET
# ============================================================

class DatasetResponse(BaseModel):
    id: str
    project_id: str
    name: str
    original_filename: str
    format: str
    stage: str
    modality: str = "tabular"
    file_size_bytes: int
    row_count: int
    col_count: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ProfileResponse(BaseModel):
    dataset_id: str
    row_count: int
    col_count: int
    memory_bytes: int
    duplicate_row_count: int
    overall_completeness: float
    quality_score: float
    columns: List[Dict[str, Any]]
    detected_target_column: Optional[str]
    detected_problem_type: Optional[str]
    correlations: List[Dict[str, Any]]


class DataPreviewResponse(BaseModel):
    columns: List[str]
    rows: List[Dict[str, Any]]
    total_rows: int


# ============================================================
# CLEANING
# ============================================================

class CleaningStepRequest(BaseModel):
    type: str   # drop_column, fill_missing, drop_missing, remove_duplicates, etc.
    column: Optional[str] = None
    params: Dict[str, Any] = {}


class CleaningRequest(BaseModel):
    steps: List[CleaningStepRequest]


class CleaningResponse(BaseModel):
    success: bool
    before_row_count: int
    after_row_count: int
    before_col_count: int
    after_col_count: int
    before_quality: float
    after_quality: float
    log: List[str]
    clean_dataset_id: str
    cached: bool = False
    cache_key: Optional[str] = None
    duration_ms: float = 0.0
    profile: Optional[Dict[str, Any]] = None


# ============================================================
# FEATURE ENGINEERING
# ============================================================

class FeatureStepRequest(BaseModel):
    op: str
    sourceColumns: List[str] = Field(default_factory=list)
    outputColumn: str = ""
    params: Dict[str, Any] = {}


class FeatureEngineeringRequest(BaseModel):
    steps: List[FeatureStepRequest]


class FeatureEngineeringResponse(BaseModel):
    success: bool
    dataset_id: str
    before_row_count: int
    after_row_count: int
    before_col_count: int
    after_col_count: int
    log: List[str]
    cached: bool = False
    cache_key: Optional[str] = None
    duration_ms: float = 0.0
    profile: Optional[Dict[str, Any]] = None


# ============================================================
# TRAINING
# ============================================================

class TrainingRequest(BaseModel):
    dataset_id: str
    target_column: Optional[str] = None
    problem_type: str = Field(..., pattern="^(classification|regression|clustering)$")
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    cv_folds: int = Field(default=5, ge=2, le=10)
    feature_columns: Optional[List[str]] = None
    include_neural_network: bool = True
    dl_epochs: int = Field(default=20, ge=3, le=100)
    force: bool = False


class VisionTrainRequest(BaseModel):
    dataset_id: str
    epochs: int = Field(default=12, ge=3, le=50)
    image_size: int = Field(default=48, ge=24, le=128)
    learning_rate: float = Field(default=0.003, gt=0.00001, le=0.1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)


class ModelResultResponse(BaseModel):
    id: str
    name: str
    algorithm: str
    problem_type: str
    framework: str = "sklearn"
    status: str
    metrics: Dict[str, float]
    cv_score: float
    cv_std: float
    train_score: float
    test_score: float
    fit_time_ms: float
    is_best: bool
    is_overfit: bool
    training_history: Optional[List[Dict[str, Any]]] = None


class TrainingRunResponse(BaseModel):
    id: str
    project_id: str
    problem_type: str
    target_column: str
    feature_columns: List[str]
    status: str
    models: List[ModelResultResponse]
    leaderboard: List[Dict[str, Any]]
    started_at: datetime
    completed_at: Optional[datetime]

    model_config = ConfigDict(from_attributes=True)


# ============================================================
# DEPLOYMENT & INFERENCE
# ============================================================

class DeploymentRequest(BaseModel):
    model_artifact_id: str
    stage: str = Field(default="production", pattern="^(staging|production)$")


class DeploymentResponse(BaseModel):
    id: str
    project_id: str
    version: str
    stage: str = "production"
    status: str
    api_key: str
    endpoint_path: str
    created_at: datetime
    curl_example: str

    model_config = ConfigDict(from_attributes=True)


class PredictRequest(BaseModel):
    features: Dict[str, Any]


class PredictResponse(BaseModel):
    deployment_id: str
    prediction_id: Optional[str] = None
    model_version: Optional[str] = None
    stage: Optional[str] = None
    prediction: Any
    probability: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    latency_ms: float
    timestamp: datetime


# ============================================================
# DRIFT
# ============================================================

class DriftReportResponse(BaseModel):
    id: str
    deployment_id: str
    overall_drift_score: float
    drift_level: str
    feature_psi: Dict[str, float]
    recommendation: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ============================================================
# EXPORT
# ============================================================

class ExportCodeResponse(BaseModel):
    filename: str
    code: str
    language: str = "python"


# ============================================================
# GOVERNANCE & MODEL REGISTRY
# ============================================================

class RegisterModelRequest(BaseModel):
    model_artifact_id: str
    registered_model_name: Optional[str] = Field(default=None, max_length=200)
    description: Optional[str] = None
    initial_stage: str = Field(default="staging", pattern="^(draft|staging)$")
    actor: str = Field(default="workspace-user", max_length=120)
    notes: Optional[str] = None


class ApproveModelRequest(BaseModel):
    approved: bool = True
    actor: str = Field(default="workspace-reviewer", max_length=120)
    notes: Optional[str] = None


class PromoteModelRequest(BaseModel):
    target_stage: str = Field(..., pattern="^(draft|staging|production|archived)$")
    actor: str = Field(default="workspace-user", max_length=120)
    force: bool = False
    reason: Optional[str] = None


class FeedbackCreateRequest(BaseModel):
    prediction_log_id: Optional[str] = None
    actual_value: Any
    source: str = Field(default="ui", pattern="^(ui|sdk|api)$")
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ============================================================
# BI ANALYTICS & MULTI-DATASET JOIN
# ============================================================

class BIFilterCondition(BaseModel):
    column: str
    op: str = Field(..., pattern="^(eq|in|range|gte|lte)$")
    value: Any


class BIAggregationSpec(BaseModel):
    column: str
    func: str = Field(..., pattern="^(count|sum|avg|min|max)$")
    alias: Optional[str] = None


class BIQueryRequest(BaseModel):
    group_by: List[str] = Field(default_factory=list)
    aggregations: List[BIAggregationSpec] = Field(default_factory=list)
    filters: List[BIFilterCondition] = Field(default_factory=list)
    order_by: Optional[str] = None
    order_dir: str = Field(default="desc", pattern="^(asc|desc)$")
    limit: int = Field(default=50, ge=1, le=500)


class DatasetJoinRequest(BaseModel):
    left_dataset_id: str
    right_dataset_id: str
    left_key: str
    right_key: str
    join_type: str = Field(default="inner", pattern="^(inner|left|right|outer)$")
    output_name: Optional[str] = Field(default=None, max_length=200)


class BIDashboardSaveRequest(BaseModel):
    id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    layout: Dict[str, Any]


# ============================================================
# SDK TRACKING & STAGE INFERENCE
# ============================================================

class StagePredictRequest(BaseModel):
    project_id: str
    model_name: Optional[str] = None
    stage: str = Field(default="production", pattern="^(staging|production)$")
    features: Dict[str, Any]


class SDKRunCreateRequest(BaseModel):
    project_id: str
    name: str = Field(..., min_length=1, max_length=200)
    algorithm: str = Field(default="custom-python", max_length=120)
    framework: str = Field(default="custom", max_length=80)
    problem_type: str = Field(default="classification", pattern="^(classification|regression|clustering|vision)$")
    target_column: Optional[str] = ""
    feature_columns: List[str] = Field(default_factory=list)
    params: Dict[str, Any] = Field(default_factory=dict)


class SDKRunUpdateRequest(BaseModel):
    status: Optional[str] = Field(default=None, pattern="^(running|completed|failed)$")
    metrics: Optional[Dict[str, float]] = None
    params: Optional[Dict[str, Any]] = None
    training_history: Optional[List[Dict[str, Any]]] = None
    register_model_name: Optional[str] = None
    stage: Optional[str] = Field(default=None, pattern="^(draft|staging|production)$")
    error_message: Optional[str] = None


# ============================================================
# PIPELINES & LINEAGE SCHEMAS (Phase 3A.2)
# ============================================================

class PipelineStepReport(BaseModel):
    id: Optional[str] = None
    step_name: str = Field(..., min_length=1, max_length=200)
    execution_order: int = 0
    status: str = Field(default="completed", pattern="^(completed|cached|failed)$")
    cache_key: Optional[str] = None
    cache_hit: bool = False
    duration_ms: float = 0.0
    inputs: Dict[str, Any] = Field(default_factory=dict)
    outputs: Dict[str, Any] = Field(default_factory=dict)
    upstream_step_ids: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None


class PipelineRunReportRequest(BaseModel):
    project_id: str
    name: str = Field(..., min_length=1, max_length=255)
    status: str = Field(default="completed", pattern="^(running|completed|failed)$")
    cache_enabled: bool = True
    duration_ms: float = 0.0
    git_commit: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    env_snapshot: Dict[str, Any] = Field(default_factory=dict)
    steps: List[PipelineStepReport] = Field(default_factory=list)


class LineageNode(BaseModel):
    id: str
    entityId: str
    kind: str
    nodeType: str
    label: str
    status: str
    metrics: Dict[str, Any] = Field(default_factory=dict)
    createdAt: Optional[str] = None


class LineageEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str


class LineageTimelineEvent(BaseModel):
    id: str
    kind: str
    label: str
    status: str
    durationMs: float = 0.0
    cacheHit: bool = False
    createdAt: Optional[str] = None


class ProjectLineageResponse(BaseModel):
    project_id: str
    nodes: List[LineageNode]
    edges: List[LineageEdge]
    timeline: List[LineageTimelineEvent]
    summary: Dict[str, int]


# ============================================================
# BATCH INFERENCE SCHEMAS (Phase 3A.3)
# ============================================================

class BatchPredictRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., min_length=1, max_length=500)


class StageBatchPredictRequest(BaseModel):
    project_id: str
    model_name: Optional[str] = None
    stage: str = Field(default="production", pattern="^(staging|production)$")
    records: List[Dict[str, Any]] = Field(..., min_length=1, max_length=500)


class BatchPredictItem(BaseModel):
    index: int
    prediction_id: str
    prediction: Any
    probability: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None


class BatchPredictResponse(BaseModel):
    deployment_id: str
    model_version: str
    stage: str
    count: int
    batch_latency_ms: float
    per_item_latency_ms: float
    predictions: List[BatchPredictItem]
    timestamp: datetime
