"""
AutoSage Core Engine — Pydantic Request/Response Schemas
Used by FastAPI routes for request validation and response serialization.
"""

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator
from typing import Optional, List, Dict, Any, Union, Literal
from datetime import datetime


# ============================================================
# AUTH & MULTI-TENANT RBAC (Task 3.1)
# ============================================================

VALID_ROLES = ("admin", "data_scientist", "analyst", "viewer")


def _validate_bcrypt_utf8_limit(v: Optional[str]) -> Optional[str]:
    if v is not None and len(v.encode("utf-8")) > 72:
        raise ValueError("Password must not exceed 72 UTF-8 bytes")
    return v


class UserRegisterRequest(BaseModel):
    email: EmailStr
    name: Optional[str] = None
    password: str = Field(..., min_length=8)
    org_name: Optional[str] = Field(default=None, max_length=200)
    role: str = Field(default="admin", pattern="^(admin|data_scientist|analyst|viewer)$")

    @field_validator("password")
    @classmethod
    def check_password_utf8_bytes(cls, v: str) -> str:
        return _validate_bcrypt_utf8_limit(v)  # type: ignore[return-value]


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str


class RefreshTokenRequest(BaseModel):
    refresh_token: Optional[str] = None


class LogoutRequest(BaseModel):
    refresh_token: Optional[str] = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"
    expires_in: Optional[int] = None
    user_id: str
    email: str
    name: Optional[str] = None
    role: str = "admin"
    org_id: Optional[str] = None
    org_name: Optional[str] = None
    api_key: Optional[str] = None
    plan_tier: str = "free"


class OrgInviteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    name: Optional[str] = Field(default=None, max_length=200)
    role: str = Field(default="data_scientist", pattern="^(admin|data_scientist|analyst|viewer)$")
    expires_in_hours: int = Field(default=72, ge=1, le=336)


class OrgInviteAcceptRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=512)
    name: Optional[str] = Field(default=None, max_length=200)
    password: Optional[str] = Field(default=None, min_length=8)

    @field_validator("password")
    @classmethod
    def check_password_utf8_bytes(cls, v: Optional[str]) -> Optional[str]:
        return _validate_bcrypt_utf8_limit(v)


class OrgSwitchRequest(BaseModel):
    org_id: str


class UserMeResponse(BaseModel):
    user_id: str
    email: str
    name: Optional[str] = None
    role: str
    org_id: Optional[str] = None
    org_name: Optional[str] = None
    plan_tier: str = "free"
    api_key: Optional[str] = None
    organizations: List[Dict[str, Any]] = Field(default_factory=list)


# ============================================================
# BILLING & QUOTAS (Task 3.2)
# ============================================================

class CheckoutRequest(BaseModel):
    plan_id: str = Field(..., pattern="^(free|pro|enterprise)$")
    provider: str = Field(default="stripe", pattern="^(stripe|lemonsqueezy|manual)$")
    success_url: Optional[str] = None
    cancel_url: Optional[str] = None


class PlanUpgradeRequest(BaseModel):
    plan_id: str = Field(..., pattern="^(free|pro|enterprise)$")
    provider: str = Field(default="manual", pattern="^(stripe|lemonsqueezy|manual)$")


class BillingWebhookRequest(BaseModel):
    provider: str = Field(default="stripe", pattern="^(stripe|lemonsqueezy)$")
    event_id: Optional[str] = Field(default=None, min_length=1, max_length=255)
    event_type: str
    org_id: str
    plan_id: str = Field(default="free", pattern="^(free|pro|enterprise)$")
    payment_status: Optional[str] = None
    subscription_status: Optional[str] = None
    external_customer_id: Optional[str] = None
    external_subscription_id: Optional[str] = None


# ============================================================
# EXTERNAL DATA CONNECTORS (Task 3.3)
# ============================================================

class DataConnectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    connector_type: str = Field(..., pattern="^(postgres|mysql|sqlite|s3_parquet|http_csv|mongodb)$")
    config: Dict[str, Any] = Field(default_factory=dict)
    test_before_save: bool = True


class DataConnectionPreviewRequest(BaseModel):
    sql_or_table: str = Field(..., min_length=1, max_length=4000)
    limit: int = Field(default=50, ge=1, le=500)


class DataConnectionImportRequest(BaseModel):
    sql_or_table: str = Field(..., min_length=1, max_length=4000)
    dataset_name: Optional[str] = Field(default=None, max_length=200)


# ============================================================
# RECURRING SCHEDULER (Task 3.4)
# ============================================================

class ScheduledJobCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    deployment_id: Optional[str] = None
    dataset_id: Optional[str] = None
    job_type: str = Field(default="drift_retrain", pattern="^(drift_retrain|connector_sync)$")
    interval_minutes: int = Field(default=60, ge=1, le=43200)
    psi_threshold: float = Field(default=0.2, ge=0.01, le=5.0)
    auto_register_staging: bool = True
    enabled: bool = True


class ScheduledJobUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    interval_minutes: Optional[int] = Field(default=None, ge=1, le=43200)
    psi_threshold: Optional[float] = Field(default=None, ge=0.01, le=5.0)
    auto_register_staging: Optional[bool] = None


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
    org_id: Optional[str] = None
    owner_id: Optional[str] = None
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


class ApprovedTypeConversionItem(BaseModel):
    column: str = Field(..., min_length=1, max_length=200)
    target_type: Literal["integer", "float", "boolean", "datetime", "string"]
    date_format: Optional[str] = Field(default=None, max_length=64)
    dayfirst: Optional[bool] = None
    on_error: Literal["fail", "null"] = "fail"


class ApproveTypeConversionsRequest(BaseModel):
    conversions: List[ApprovedTypeConversionItem] = Field(..., min_length=1)


class ApproveTypeConversionsResponse(BaseModel):
    success: bool
    dataset_id: str
    converted_columns: List[str]
    log: List[str]
    profile: Dict[str, Any]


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
# TRAINING (Updated for Tasks 4.0 & 4.1)
# ============================================================

def _validate_bounded_params(params: Optional[Dict[str, Union[int, float]]], bounds: Dict[str, tuple[float, float]]) -> Optional[Dict[str, Union[int, float]]]:
    if params is None:
        return None
    cleaned: Dict[str, Union[int, float]] = {}
    for k, v in params.items():
        if k not in bounds:
            raise ValueError(f"Unsupported hyperparameter override '{k}'. Allowed: {sorted(bounds.keys())}")
        lo, hi = bounds[k]
        num = float(v)
        if num < lo or num > hi:
            raise ValueError(f"Parameter '{k}'={num} must be within [{lo}, {hi}]")
        cleaned[k] = int(num) if isinstance(v, int) and k in ("n_estimators", "num_leaves", "max_depth") else num
    return cleaned


class CustomTrainingConfig(BaseModel):
    """Bounded declarative Low-Code training overrides (zero arbitrary code execution)."""
    mlp_hidden_dims: Optional[List[int]] = Field(default=None, min_length=1, max_length=5)
    mlp_dropout: Optional[float] = Field(default=None, ge=0.0, le=0.6)
    mlp_learning_rate: Optional[float] = Field(default=None, ge=1e-5, le=0.1)
    lgbm_params: Optional[Dict[str, Union[int, float]]] = None
    xgb_params: Optional[Dict[str, Union[int, float]]] = None
    class_weight_balanced: bool = False
    decision_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    label_map: Optional[Dict[str, Any]] = None
    optuna_search_space: Optional[Dict[str, Any]] = None

    @field_validator("mlp_hidden_dims")
    @classmethod
    def _validate_hidden_dims(cls, v: Optional[List[int]]) -> Optional[List[int]]:
        if v is None:
            return None
        for h in v:
            if h < 8 or h > 512:
                raise ValueError("Each MLP hidden layer dimension must be between 8 and 512")
        return v

    @field_validator("lgbm_params")
    @classmethod
    def _validate_lgbm(cls, v: Optional[Dict[str, Union[int, float]]]):
        return _validate_bounded_params(v, {
            "n_estimators": (5, 300),
            "learning_rate": (0.005, 0.5),
            "num_leaves": (4, 128),
            "max_depth": (-1, 16),
            "subsample": (0.3, 1.0),
        })

    @field_validator("xgb_params")
    @classmethod
    def _validate_xgb(cls, v: Optional[Dict[str, Union[int, float]]]):
        return _validate_bounded_params(v, {
            "n_estimators": (5, 300),
            "learning_rate": (0.005, 0.5),
            "max_depth": (2, 12),
            "subsample": (0.3, 1.0),
            "colsample_bytree": (0.3, 1.0),
        })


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
    enable_optuna: bool = False
    optuna_trials: int = Field(default=8, ge=3, le=50)
    custom_config: Optional[CustomTrainingConfig] = None


class VisualJoinNodeSchema(BaseModel):
    dataset_id: str
    alias: Optional[str] = None
    selected_columns: Optional[List[str]] = None


class VisualJoinEdgeSchema(BaseModel):
    left_alias: str
    left_key: str
    right_alias: str
    right_key: str
    join_type: str = Field(default="inner", pattern="^(inner|left|right|outer|full)$")


class VisualJoinFilterSchema(BaseModel):
    alias: str
    column: str
    op: str = Field(default="eq", pattern="^(eq|neq|gt|gte|lt|lte|contains)$")
    value: Any = None


class VisualComputedColumnSchema(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    expression: str = Field(..., min_length=1, max_length=500)


class VisualJoinCompileRequest(BaseModel):
    project_id: str
    nodes: List[VisualJoinNodeSchema] = Field(..., min_length=1, max_length=8)
    edges: List[VisualJoinEdgeSchema] = Field(default_factory=list)
    filters: List[VisualJoinFilterSchema] = Field(default_factory=list)
    computed_columns: List[VisualComputedColumnSchema] = Field(default_factory=list)
    output_name: Optional[str] = None
    dry_run: bool = True
    preview_limit: int = Field(default=10, ge=1, le=200)


class VisionTrainRequest(BaseModel):
    dataset_id: str
    epochs: int = Field(default=12, ge=3, le=50)
    image_size: int = Field(default=48, ge=24, le=224)
    learning_rate: float = Field(default=0.003, gt=0.00001, le=0.1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    architecture: str = Field(
        default="compact_cnn",
        pattern="^(compact_cnn|resnet18|mobilenet_v3_small|yolo_detector)$",
    )
    pretrained: bool = True
    task_type: str = Field(default="classification", pattern="^(classification|object_detection)$")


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
    optuna_params: Optional[Dict[str, Any]] = None
    params: Optional[Dict[str, Any]] = None
    decision_threshold: Optional[float] = None
    label_map: Optional[Dict[str, Any]] = None
    mlflow_run_id: Optional[str] = None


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
    features: Dict[str, Any] = Field(default_factory=dict)
    entity_id: Optional[str] = Field(default=None, max_length=256)
    feature_view_id: Optional[str] = None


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
    feature_cache_hit: Optional[bool] = None
    feature_lookup_ms: Optional[float] = None
    hydrated_features_count: int = 0
    feature_backend: Optional[str] = None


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
    override: bool = False
    reason: Optional[str] = None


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
    preserve_null_groups: bool = False
    order_as_datetime: bool = False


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
    features: Dict[str, Any] = Field(default_factory=dict)
    entity_id: Optional[str] = Field(default=None, max_length=256)
    feature_view_id: Optional[str] = None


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


# ============================================================
# LLM OPS GATEWAY, COST INTELLIGENCE & AI SECURITY / EVALS (Tasks 4.2 & 4.3)
# ============================================================

class LLMChatMessage(BaseModel):
    role: str
    content: str


class LLMChatCompletionRequest(BaseModel):
    provider: str = Field(default="openai", pattern="^(openai|anthropic|gemini|groq|ollama)$")
    model: str = Field(default="gpt-4o-mini")
    messages: List[LLMChatMessage]
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=512, ge=1, le=32768)
    project_id: Optional[str] = None
    project_tag: Optional[str] = Field(default=None, max_length=100)
    redact_pii: bool = True
    block_injections: bool = True
    simulate_if_unconfigured: bool = False


class OrgProviderKeyRequest(BaseModel):
    provider: str = Field(..., pattern="^(openai|anthropic|gemini|groq|ollama)$")
    api_key: str = Field(default="")
    base_url: Optional[str] = None
    default_model: Optional[str] = None


class OrgLLMBudgetUpdateRequest(BaseModel):
    monthly_budget_usd: float = Field(..., ge=0.0, le=1000000.0)
    alert_threshold_pct: float = Field(default=80.0, ge=1.0, le=100.0)
    hard_cap_enabled: bool = True


class AISecurityScanRequest(BaseModel):
    text: str
    redact_pii: bool = True
    scan_injection: bool = True


class LLMEvalCaseInput(BaseModel):
    prompt: str
    expected_output: str
    reference_context: Optional[str] = None
    actual_output: Optional[str] = None


class LLMEvalRunRequest(BaseModel):
    name: str = Field(default="Prompt & RAG Evaluation", min_length=1, max_length=200)
    project_id: Optional[str] = None
    provider: str = Field(default="openai", pattern="^(openai|anthropic|gemini|groq|ollama)$")
    model: str = Field(default="gpt-4o-mini")
    cases: List[LLMEvalCaseInput] = Field(..., min_length=1)
    use_gateway: bool = False
    simulate_if_unconfigured: bool = False


# ============================================================
# PHASE A: EDGE TELEMETRY INGESTION & ALERT CHANNELS
# ============================================================

class TelemetryRecordInput(BaseModel):
    input: Dict[str, Any] = Field(default_factory=dict)
    prediction: Any
    probability: Optional[float] = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    source: str = Field(default="sdk", max_length=40)


class TelemetryBatchRequest(BaseModel):
    deployment_id: Optional[str] = None
    records: List[TelemetryRecordInput] = Field(..., min_length=1, max_length=1000)


class AlertChannelCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    channel_type: str = Field(default="slack", pattern="^(slack|discord|webhook)$")
    webhook_url: str = Field(..., min_length=8, max_length=1024)
    project_id: Optional[str] = None
    events: List[str] = Field(default_factory=lambda: ["drift", "budget_cap", "retrain_failed"])
    enabled: bool = True


class PostProcessingUpdateRequest(BaseModel):
    decision_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    label_map: Optional[Dict[str, Any]] = None


# ============================================================
# PHASE C: LIVE CROSS-DB FEDERATION & REDIS FEATURE CACHE
# ============================================================

class FederatedNodeSchema(BaseModel):
    source_type: str = Field(default="dataset", pattern="^(dataset|connection)$")
    dataset_id: Optional[str] = None
    connection_id: Optional[str] = None
    table_name: Optional[str] = Field(default=None, max_length=256)
    alias: Optional[str] = None
    selected_columns: Optional[List[str]] = None


class FederatedJoinCompileRequest(BaseModel):
    project_id: str
    nodes: List[FederatedNodeSchema] = Field(..., min_length=1, max_length=8)
    edges: List[VisualJoinEdgeSchema] = Field(default_factory=list)
    filters: List[VisualJoinFilterSchema] = Field(default_factory=list)
    computed_columns: List[VisualComputedColumnSchema] = Field(default_factory=list)
    output_name: Optional[str] = None
    dry_run: bool = True
    preview_limit: int = Field(default=25, ge=1, le=500)
    source_row_limit: int = Field(default=25000, ge=10, le=100000)


class OnlineFeatureViewCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    dataset_id: str
    entity_key: str = Field(..., min_length=1, max_length=200)
    feature_columns: Optional[List[str]] = None
    ttl_seconds: int = Field(default=86400, ge=60, le=2592000)
    max_rows: int = Field(default=50000, ge=1, le=200000)


class DeploymentFeatureBindRequest(BaseModel):
    feature_view_id: Optional[str] = None
    entity_key_column: Optional[str] = None


_FORBIDDEN_CONTEXT_KEYS = frozenset({
    "apikey",
    "api_key",
    "accesstoken",
    "access_token",
    "token",
    "secret",
    "secret_key",
    "password",
    "authorization",
    "curlexample",
    "curl_example",
    "encrypted_api_key",
    "encrypted_config",
    "encrypted_url",
    "private_key",
    "webhook_url",
})


def _assert_no_secret_keys(obj: Any, path: str = "context") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in _FORBIDDEN_CONTEXT_KEYS or kl.endswith(("_secret", "_password", "_apikey", "_api_key", "_token")):
                raise ValueError(f"Sensitive field '{path}.{k}' is not permitted in studio chat context")
            _assert_no_secret_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_secret_keys(item, f"{path}[{idx}]")


class StudioDeploymentContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Optional[str] = None
    modelName: Optional[str] = None
    version: Optional[str] = None
    stage: Optional[str] = None
    status: Optional[str] = None
    endpoint: Optional[str] = None
    predictionCount: Optional[int] = None
    totalPredictions: Optional[int] = None
    avgLatencyMs: Optional[float] = None
    createdAt: Optional[Union[int, float, str]] = None


class StudioChatContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    projectName: Optional[str] = None
    currentStage: Optional[str] = None
    activeStage: Optional[str] = None
    dataset: Optional[Dict[str, Any]] = None
    profile: Optional[Dict[str, Any]] = None
    cleaning: Optional[Dict[str, Any]] = None
    trainingRun: Optional[Dict[str, Any]] = None
    explainability: Optional[Dict[str, Any]] = None
    deployments: List[StudioDeploymentContext] = Field(default_factory=list)
    driftReports: List[Dict[str, Any]] = Field(default_factory=list)
    insights: List[Dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _reject_sensitive_nested_fields(self) -> "StudioChatContext":
        _assert_no_secret_keys(self.model_dump())
        return self


class StudioChatHistoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=16000)


class StudioChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=4000)
    project_id: Optional[str] = None
    context: StudioChatContext = Field(default_factory=StudioChatContext)
    history: List[StudioChatHistoryItem] = Field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None

    @model_validator(mode="after")
    def _reject_sensitive_history_or_context(self) -> "StudioChatRequest":
        _assert_no_secret_keys(self.model_dump())
        return self
