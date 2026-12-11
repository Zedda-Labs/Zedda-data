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


class ModelResultResponse(BaseModel):
    id: str
    name: str
    algorithm: str
    problem_type: str
    status: str
    metrics: Dict[str, float]
    cv_score: float
    cv_std: float
    train_score: float
    test_score: float
    fit_time_ms: float
    is_best: bool
    is_overfit: bool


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


class DeploymentResponse(BaseModel):
    id: str
    project_id: str
    version: str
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
