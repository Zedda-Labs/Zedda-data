"""
AutoSage Core Engine — SQLAlchemy Database Models
All persistent entities for the AutoSage PaaS.
"""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime, Text, JSON, ForeignKey,
)
from sqlalchemy.orm import relationship
from database import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """Return naive UTC datetime without deprecated datetime.utcnow()."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ============================================================
# USER & ORGANIZATION
# ============================================================

class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=generate_uuid)
    email = Column(String, unique=True, nullable=False, index=True)
    name = Column(String, nullable=True)
    hashed_password = Column(String, nullable=True)
    api_key = Column(String, unique=True, nullable=True, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    org = relationship("Organization", back_populates="users")
    projects = relationship("Project", back_populates="owner")


class Organization(Base):
    __tablename__ = "organizations"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    created_at = Column(DateTime, default=utc_now)

    users = relationship("User", back_populates="org")
    projects = relationship("Project", back_populates="org")


# ============================================================
# PROJECT
# ============================================================

class Project(Base):
    __tablename__ = "projects"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    current_stage = Column(String, default="source")
    owner_id = Column(String, ForeignKey("users.id"), nullable=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    owner = relationship("User", back_populates="projects")
    org = relationship("Organization", back_populates="projects")
    datasets = relationship("Dataset", back_populates="project", cascade="all, delete-orphan")
    training_runs = relationship("TrainingRun", back_populates="project", cascade="all, delete-orphan")
    deployments = relationship("Deployment", back_populates="project", cascade="all, delete-orphan")
    registered_models = relationship("RegisteredModel", back_populates="project", cascade="all, delete-orphan")
    bi_dashboards = relationship("BIDashboard", back_populates="project", cascade="all, delete-orphan")
    audit_logs = relationship("GovernanceAuditLog", back_populates="project", cascade="all, delete-orphan")
    step_caches = relationship("StepExecutionCache", back_populates="project", cascade="all, delete-orphan")
    pipeline_runs = relationship("PipelineRun", back_populates="project", cascade="all, delete-orphan")


# ============================================================
# DATASET
# ============================================================

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    format = Column(String, nullable=False)         # csv, excel, parquet, json, image_zip
    stage = Column(String, default="raw")           # raw, clean, feature
    modality = Column(String, default="tabular")    # tabular, vision
    file_size_bytes = Column(Integer, default=0)
    row_count = Column(Integer, default=0)
    col_count = Column(Integer, default=0)
    storage_key = Column(String, nullable=True)     # S3/MinIO object key
    parent_dataset_id = Column(String, nullable=True)
    duration_ms = Column(Float, default=0.0)
    cache_key = Column(String, nullable=True, index=True)
    profile_json = Column(JSON, nullable=True)      # Full profiling results
    cleaning_log_json = Column(JSON, nullable=True) # Applied cleaning steps
    metadata_json = Column(JSON, nullable=True)     # Vision / multi-table metadata
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="datasets")


# ============================================================
# TRAINING RUN & MODEL
# ============================================================

class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    dataset_id = Column(String, ForeignKey("datasets.id"), nullable=True)
    mlflow_run_id = Column(String, nullable=True)
    problem_type = Column(String, nullable=False)    # classification, regression, clustering
    target_column = Column(String, nullable=True)
    feature_columns = Column(JSON, nullable=True)
    test_size = Column(Float, default=0.2)
    cv_folds = Column(Integer, default=5)
    status = Column(String, default="running")       # running, completed, failed
    leaderboard_json = Column(JSON, nullable=True)
    best_model_id = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    duration_ms = Column(Float, default=0.0)
    cache_key = Column(String, nullable=True, index=True)
    cache_hit = Column(Boolean, default=False)
    params_json = Column(JSON, nullable=True)
    env_snapshot_json = Column(JSON, nullable=True)
    started_at = Column(DateTime, default=utc_now)
    completed_at = Column(DateTime, nullable=True)

    project = relationship("Project", back_populates="training_runs")
    models = relationship("ModelArtifact", back_populates="training_run", cascade="all, delete-orphan")


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"

    id = Column(String, primary_key=True, default=generate_uuid)
    training_run_id = Column(String, ForeignKey("training_runs.id"), nullable=False)
    name = Column(String, nullable=False)
    algorithm = Column(String, nullable=False)
    problem_type = Column(String, nullable=False)
    status = Column(String, default="trained")       # trained, failed
    metrics_json = Column(JSON, nullable=True)
    cv_score = Column(Float, default=0.0)
    cv_std = Column(Float, default=0.0)
    train_score = Column(Float, default=0.0)
    test_score = Column(Float, default=0.0)
    fit_time_ms = Column(Float, default=0.0)
    is_best = Column(Boolean, default=False)
    is_overfit = Column(Boolean, default=False)
    storage_key = Column(String, nullable=True)      # S3/MinIO key for .joblib or .pt pipeline
    framework = Column(String, default="sklearn")    # sklearn, lightgbm, xgboost, pytorch, torchvision, custom
    artifact_format = Column(String, default="joblib")  # joblib, torch_state, json
    training_history_json = Column(JSON, nullable=True) # Per-epoch loss/accuracy history for DL/CV
    target_classes_json = Column(JSON, nullable=True)
    explainability_json = Column(JSON, nullable=True)
    mlflow_run_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    training_run = relationship("TrainingRun", back_populates="models")


# ============================================================
# DEPLOYMENT
# ============================================================

class Deployment(Base):
    __tablename__ = "deployments"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    model_artifact_id = Column(String, ForeignKey("model_artifacts.id"), nullable=False)
    version = Column(String, nullable=False)         # e.g. "v1", "v2"
    stage = Column(String, default="production")     # staging, production, archived
    model_version_id = Column(String, nullable=True) # Optional link to ModelVersion in Registry
    status = Column(String, default="active")        # active, retired, rolled_back
    api_key = Column(String, unique=True, nullable=False, index=True)
    endpoint_path = Column(String, nullable=False)   # /api/v1/predict/{id}
    feature_columns = Column(JSON, nullable=True)
    target_column = Column(String, nullable=True)
    problem_type = Column(String, nullable=True)
    total_predictions = Column(Integer, default=0)
    avg_latency_ms = Column(Float, default=0.0)
    baseline_distributions_json = Column(JSON, nullable=True)  # For PSI drift calculation
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="deployments")
    prediction_logs = relationship("PredictionLog", back_populates="deployment", cascade="all, delete-orphan")
    feedbacks = relationship("PredictionFeedback", back_populates="deployment", cascade="all, delete-orphan")


# ============================================================
# PREDICTION LOG, FEEDBACK & DRIFT REPORT
# ============================================================

class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id"), nullable=False)
    input_json = Column(JSON, nullable=False)
    output_json = Column(JSON, nullable=False)
    latency_ms = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utc_now)

    deployment = relationship("Deployment", back_populates="prediction_logs")


class PredictionFeedback(Base):
    __tablename__ = "prediction_feedback"

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id"), nullable=False)
    prediction_log_id = Column(String, ForeignKey("prediction_logs.id"), nullable=True)
    actual_json = Column(JSON, nullable=False)
    is_correct = Column(Boolean, nullable=True)
    source = Column(String, default="ui")            # ui, sdk, api
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    deployment = relationship("Deployment", back_populates="feedbacks")


class DriftReport(Base):
    __tablename__ = "drift_reports"

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id"), nullable=False)
    overall_drift_score = Column(Float, default=0.0)
    drift_level = Column(String, default="none")     # none, low, medium, high
    feature_psi_json = Column(JSON, nullable=True)   # Per-feature PSI values
    recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


# ============================================================
# MODEL GOVERNANCE REGISTRY & AUDIT LOGS
# ============================================================

class RegisteredModel(Base):
    __tablename__ = "registered_models"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    model_type = Column(String, default="tabular_ml")  # tabular_ml, tabular_dl, vision_cnn, sdk_custom
    current_staging_version_id = Column(String, nullable=True)
    current_production_version_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    project = relationship("Project", back_populates="registered_models")
    versions = relationship("ModelVersion", back_populates="registered_model", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(String, primary_key=True, default=generate_uuid)
    registered_model_id = Column(String, ForeignKey("registered_models.id"), nullable=False)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    training_run_id = Column(String, ForeignKey("training_runs.id"), nullable=True)
    model_artifact_id = Column(String, ForeignKey("model_artifacts.id"), nullable=True)
    version = Column(Integer, nullable=False)
    stage = Column(String, default="draft")          # draft, staging, production, archived
    algorithm = Column(String, nullable=False)
    framework = Column(String, default="sklearn")
    metrics_json = Column(JSON, nullable=True)
    params_json = Column(JSON, nullable=True)
    model_card_json = Column(JSON, nullable=True)
    is_approved = Column(Boolean, default=False)
    approved_by = Column(String, nullable=True)
    approved_at = Column(DateTime, nullable=True)
    promoted_by = Column(String, nullable=True)
    promoted_at = Column(DateTime, nullable=True)
    deployment_id = Column(String, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    registered_model = relationship("RegisteredModel", back_populates="versions")


class GovernanceAuditLog(Base):
    __tablename__ = "governance_audit_logs"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    entity_type = Column(String, nullable=False)     # model_version, deployment, training_run
    entity_id = Column(String, nullable=False)
    action = Column(String, nullable=False)          # registered, approved, promoted_staging, promoted_production, archived, rollback, feedback_logged
    actor = Column(String, default="system")
    from_stage = Column(String, nullable=True)
    to_stage = Column(String, nullable=True)
    details_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="audit_logs")


# ============================================================
# POWERBI-GRADE CUSTOM ANALYTICS DASHBOARDS
# ============================================================

class BIDashboard(Base):
    __tablename__ = "bi_dashboards"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    layout_json = Column(JSON, nullable=False)       # Saved widgets, slicers, theme settings
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    project = relationship("Project", back_populates="bi_dashboards")


# ============================================================
# ZENML-STYLE CONTENT-HASH STEP EXECUTION CACHE
# ============================================================

class StepExecutionCache(Base):
    __tablename__ = "step_execution_cache"

    cache_key = Column(String, primary_key=True)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False, index=True)
    step_type = Column(String, nullable=False)       # profile, clean, features, train, sdk_step
    output_entity_id = Column(String, nullable=False)
    output_payload_json = Column(JSON, nullable=True)
    duration_ms = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="step_caches")


# ============================================================
# ZENML-STYLE SDK PIPELINES & STEP RUNS
# ============================================================

class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False, index=True)
    name = Column(String, nullable=False)
    status = Column(String, default="completed")       # running, completed, failed
    cache_enabled = Column(Boolean, default=True)
    duration_ms = Column(Float, default=0.0)
    git_commit = Column(String, nullable=True)
    params_json = Column(JSON, nullable=True)
    env_snapshot_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    completed_at = Column(DateTime, nullable=True)

    project = relationship("Project", back_populates="pipeline_runs")
    steps = relationship(
        "PipelineStepRun",
        back_populates="pipeline_run",
        cascade="all, delete-orphan",
        order_by="PipelineStepRun.execution_order",
    )


class PipelineStepRun(Base):
    __tablename__ = "pipeline_step_runs"

    id = Column(String, primary_key=True, default=generate_uuid)
    pipeline_run_id = Column(String, ForeignKey("pipeline_runs.id"), nullable=False, index=True)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False, index=True)
    step_name = Column(String, nullable=False)
    execution_order = Column(Integer, default=0)
    status = Column(String, default="completed")       # completed, cached, failed
    cache_key = Column(String, nullable=True, index=True)
    cache_hit = Column(Boolean, default=False)
    duration_ms = Column(Float, default=0.0)
    inputs_json = Column(JSON, nullable=True)
    outputs_json = Column(JSON, nullable=True)
    upstream_step_ids_json = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    pipeline_run = relationship("PipelineRun", back_populates="steps")
