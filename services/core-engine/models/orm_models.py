"""
AutoSage Core Engine — SQLAlchemy Database Models
All persistent entities for the AutoSage Multi-Tenant SaaS & Enterprise AI Platform.
"""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime, Text, JSON, ForeignKey, UniqueConstraint, Index,
)
from sqlalchemy.orm import relationship
from database import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """Return naive UTC datetime without deprecated datetime.utcnow()."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ============================================================
# USER, ORGANIZATION & MULTI-TENANT RBAC
# ============================================================

class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=generate_uuid)
    email = Column(String, unique=True, nullable=False, index=True)
    name = Column(String, nullable=True)
    hashed_password = Column(String, nullable=True)
    role = Column(String, default="admin")  # admin, data_scientist, analyst, viewer
    api_key = Column(String, unique=True, nullable=True, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    org = relationship("Organization", back_populates="users")
    memberships = relationship("OrgMembership", back_populates="user", cascade="all, delete-orphan")
    projects = relationship("Project", back_populates="owner")


class Organization(Base):
    __tablename__ = "organizations"

    id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    slug = Column(String, unique=True, nullable=True, index=True)
    plan_tier = Column(String, default="free")  # free, pro, enterprise
    owner_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    users = relationship("User", back_populates="org")
    memberships = relationship("OrgMembership", back_populates="org", cascade="all, delete-orphan")
    projects = relationship("Project", back_populates="org")
    subscriptions = relationship("OrgSubscription", back_populates="org", cascade="all, delete-orphan")


class OrgMembership(Base):
    __tablename__ = "org_memberships"
    __table_args__ = (UniqueConstraint("user_id", "org_id", name="uq_user_org_membership"),)

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=False, index=True)
    role = Column(String, default="data_scientist")  # admin, data_scientist, analyst, viewer
    created_at = Column(DateTime, default=utc_now)

    user = relationship("User", back_populates="memberships")
    org = relationship("Organization", back_populates="memberships")


class OrgInvitation(Base):
    __tablename__ = "org_invitations"

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    email = Column(String, nullable=False, index=True)
    invited_name = Column(String, nullable=True)
    role = Column(String, nullable=False, default="data_scientist")
    invited_by_user_id = Column(String, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    token_hash = Column(String, unique=True, nullable=False, index=True)
    status = Column(String, nullable=False, default="pending")  # pending, accepted, revoked, expired
    expires_at = Column(DateTime, nullable=False)
    accepted_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    org = relationship("Organization")


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    family_id = Column(String, nullable=False, index=True)
    refresh_token_hash = Column(String, unique=True, nullable=False, index=True)
    access_jti = Column(String, nullable=False, index=True)
    org_id = Column(String, ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True)
    role = Column(String, nullable=False, default="admin")
    expires_at = Column(DateTime, nullable=False)
    revoked_at = Column(DateTime, nullable=True)
    replaced_by_session_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    jti = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    expires_at = Column(DateTime, nullable=True)
    revoked_at = Column(DateTime, default=utc_now)


# ============================================================
# SAAS PLANS, SUBSCRIPTIONS & USAGE METERING (Task 3.2)
# ============================================================

class PlanTier(Base):
    __tablename__ = "plan_tiers"

    id = Column(String, primary_key=True)  # free, pro, enterprise
    name = Column(String, nullable=False)
    price_monthly_usd = Column(Float, default=0.0)
    max_csv_size_mb = Column(Integer, default=10)
    max_concurrent_deployments = Column(Integer, default=2)
    max_monthly_training_runs = Column(Integer, default=10)
    max_monthly_predictions = Column(Integer, default=5000)
    max_monthly_bi_queries = Column(Integer, default=200)
    max_monthly_llm_tokens = Column(Integer, default=100000)
    features_json = Column(JSON, nullable=True)


class OrgSubscription(Base):
    __tablename__ = "org_subscriptions"

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=False, unique=True, index=True)
    plan_id = Column(String, ForeignKey("plan_tiers.id"), nullable=False, default="free")
    status = Column(String, default="active")  # active, past_due, canceled
    billing_provider = Column(String, default="manual")  # manual, stripe, lemonsqueezy
    external_customer_id = Column(String, nullable=True)
    external_subscription_id = Column(String, nullable=True)
    current_period_start = Column(DateTime, default=utc_now)
    current_period_end = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    org = relationship("Organization", back_populates="subscriptions")


class BillingWebhookEvent(Base):
    __tablename__ = "billing_webhook_events"
    __table_args__ = (UniqueConstraint("provider", "event_id", name="uq_billing_webhook_provider_event"),)

    id = Column(String, primary_key=True, default=generate_uuid)
    provider = Column(String, nullable=False, index=True)
    event_id = Column(String, nullable=False, index=True)
    event_type = Column(String, nullable=False)
    org_id = Column(String, ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True, index=True)
    outcome = Column(String, nullable=False, default="processed")
    processed_at = Column(DateTime, default=utc_now)


class UsageLedger(Base):
    __tablename__ = "usage_ledgers"
    __table_args__ = (
        Index("ix_usage_ledgers_org_period_metric", "org_id", "period_ym", "metric"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=False, index=True)
    project_id = Column(String, nullable=True, index=True)
    period_ym = Column(String, nullable=False, index=True)  # YYYY-MM
    metric = Column(String, nullable=False, index=True)     # rows_ingested, training_minutes, training_runs, predictions, bi_queries, active_deployments, llm_tokens
    quantity = Column(Float, default=0.0)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)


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
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True, index=True)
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
    data_connections = relationship("DataConnection", back_populates="project", cascade="all, delete-orphan")
    scheduled_jobs = relationship("ScheduledJob", back_populates="project", cascade="all, delete-orphan")
    online_feature_views = relationship("OnlineFeatureView", back_populates="project", cascade="all, delete-orphan")


# ============================================================
# DATASET & EXTERNAL DATA CONNECTORS (Task 3.3)
# ============================================================

class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        Index("ix_datasets_project_created", "project_id", "created_at"),
        Index("ix_datasets_project_stage", "project_id", "stage"),
    )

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
    metadata_json = Column(JSON, nullable=True)     # Vision / multi-table / connector metadata
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="datasets")


class DataConnection(Base):
    __tablename__ = "data_connections"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True)
    name = Column(String, nullable=False)
    connector_type = Column(String, nullable=False)  # postgres, mysql, sqlite, s3_parquet, http_csv
    encrypted_config = Column(Text, nullable=False)
    last_tested_at = Column(DateTime, nullable=True)
    last_status = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="data_connections")


# ============================================================
# TRAINING RUN & MODEL
# ============================================================

class TrainingRun(Base):
    __tablename__ = "training_runs"
    __table_args__ = (
        Index("ix_training_runs_project_started", "project_id", "started_at"),
        Index("ix_training_runs_project_status", "project_id", "status"),
        Index("ix_training_runs_dataset_id", "dataset_id"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    dataset_id = Column(String, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    mlflow_run_id = Column(String, nullable=True)
    problem_type = Column(String, nullable=False)    # classification, regression, clustering, vision
    target_column = Column(String, nullable=True)
    feature_columns = Column(JSON, nullable=True)
    test_size = Column(Float, default=0.2)
    cv_folds = Column(Integer, default=5)
    status = Column(String, default="running")       # queued, running, completed, failed
    leaderboard_json = Column(JSON, nullable=True)
    best_model_id = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    duration_ms = Column(Float, default=0.0)
    cache_key = Column(String, nullable=True, index=True)
    cache_hit = Column(Boolean, default=False)
    params_json = Column(JSON, nullable=True)
    env_snapshot_json = Column(JSON, nullable=True)
    config_json = Column(JSON, nullable=True)       # Optuna, architecture, worker metadata
    started_at = Column(DateTime, default=utc_now)
    completed_at = Column(DateTime, nullable=True)

    project = relationship("Project", back_populates="training_runs")
    models = relationship("ModelArtifact", back_populates="training_run", cascade="all, delete-orphan")


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    __table_args__ = (
        Index("ix_model_artifacts_run_best", "training_run_id", "is_best"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    training_run_id = Column(String, ForeignKey("training_runs.id", ondelete="CASCADE"), nullable=False)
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
    onnx_storage_key = Column(String, nullable=True) # S3/MinIO key for .onnx model
    framework = Column(String, default="sklearn")    # sklearn, lightgbm, xgboost, pytorch, torchvision, custom
    artifact_format = Column(String, default="joblib")  # joblib, torch_state, json
    training_history_json = Column(JSON, nullable=True) # Per-epoch loss/accuracy history for DL/CV
    optuna_params_json = Column(JSON, nullable=True)
    params_json = Column(JSON, nullable=True)
    decision_threshold = Column(Float, nullable=True)
    label_map_json = Column(JSON, nullable=True)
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
    __table_args__ = (
        Index("ix_deployments_project_status_stage", "project_id", "status", "stage"),
        Index("ix_deployments_project_created", "project_id", "created_at"),
        Index("ix_deployments_artifact_id", "model_artifact_id"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    model_artifact_id = Column(String, ForeignKey("model_artifacts.id", ondelete="CASCADE"), nullable=False)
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
    feature_view_id = Column(String, nullable=True)
    entity_key_column = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="deployments")
    prediction_logs = relationship("PredictionLog", back_populates="deployment", cascade="all, delete-orphan")
    feedbacks = relationship("PredictionFeedback", back_populates="deployment", cascade="all, delete-orphan")


# ============================================================
# PREDICTION LOG, FEEDBACK & DRIFT REPORT
# ============================================================

class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    __table_args__ = (
        Index("ix_prediction_logs_dep_created", "deployment_id", "created_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id", ondelete="CASCADE"), nullable=False)
    input_json = Column(JSON, nullable=False)
    output_json = Column(JSON, nullable=False)
    latency_ms = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utc_now)

    deployment = relationship("Deployment", back_populates="prediction_logs")


class PredictionFeedback(Base):
    __tablename__ = "prediction_feedback"
    __table_args__ = (
        Index("ix_prediction_feedback_dep_created", "deployment_id", "created_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id", ondelete="CASCADE"), nullable=False)
    prediction_log_id = Column(String, ForeignKey("prediction_logs.id", ondelete="SET NULL"), nullable=True)
    actual_json = Column(JSON, nullable=False)
    is_correct = Column(Boolean, nullable=True)
    source = Column(String, default="ui")            # ui, sdk, api
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    deployment = relationship("Deployment", back_populates="feedbacks")


class DriftReport(Base):
    __tablename__ = "drift_reports"
    __table_args__ = (
        Index("ix_drift_reports_dep_created", "deployment_id", "created_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id", ondelete="CASCADE"), nullable=False)
    overall_drift_score = Column(Float, default=0.0)
    drift_level = Column(String, default="none")     # none, low, medium, high
    feature_psi_json = Column(JSON, nullable=True)   # Per-feature PSI values
    recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


# ============================================================
# RECURRING SCHEDULER JOBS (Task 3.4)
# ============================================================

class ScheduledJob(Base):
    __tablename__ = "scheduled_jobs"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    deployment_id = Column(String, ForeignKey("deployments.id", ondelete="SET NULL"), nullable=True)
    dataset_id = Column(String, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    name = Column(String, nullable=False)
    job_type = Column(String, default="drift_retrain")  # drift_retrain, connector_sync
    interval_minutes = Column(Integer, default=60)
    psi_threshold = Column(Float, default=0.2)
    auto_register_staging = Column(Boolean, default=True)
    enabled = Column(Boolean, default=True)
    locked_by = Column(String, nullable=True)
    locked_until = Column(DateTime, nullable=True)
    last_run_at = Column(DateTime, nullable=True)
    next_run_at = Column(DateTime, nullable=True)
    last_status = Column(String, nullable=True)
    last_result_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    project = relationship("Project", back_populates="scheduled_jobs")


# ============================================================
# MODEL GOVERNANCE REGISTRY & AUDIT LOGS
# ============================================================

class RegisteredModel(Base):
    __tablename__ = "registered_models"
    __table_args__ = (
        Index("ix_registered_models_project_updated", "project_id", "updated_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    model_type = Column(String, default="tabular_ml")  # tabular_ml, tabular_dl, vision_cnn, vision_detector, sdk_custom
    current_staging_version_id = Column(String, nullable=True)
    current_production_version_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    project = relationship("Project", back_populates="registered_models")
    versions = relationship("ModelVersion", back_populates="registered_model", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        Index("ix_model_versions_reg_ver", "registered_model_id", "version"),
        Index("ix_model_versions_project", "project_id"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    registered_model_id = Column(String, ForeignKey("registered_models.id", ondelete="CASCADE"), nullable=False)
    project_id = Column(String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    training_run_id = Column(String, ForeignKey("training_runs.id", ondelete="SET NULL"), nullable=True)
    model_artifact_id = Column(String, ForeignKey("model_artifacts.id", ondelete="SET NULL"), nullable=True)
    version = Column(Integer, nullable=False)
    stage = Column(String, default="draft")          # draft, staging, production, archived
    algorithm = Column(String, nullable=False)
    framework = Column(String, default="sklearn")
    metrics_json = Column(JSON, nullable=True)
    params_json = Column(JSON, nullable=True)
    model_card_json = Column(JSON, nullable=True)
    is_approved = Column(Boolean, default=False)
    registered_by = Column(String, nullable=True)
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
    __table_args__ = (
        Index("ix_gov_audit_project_created", "project_id", "created_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    entity_type = Column(String, nullable=False)     # model_version, deployment, training_run, llm_security, scheduler
    entity_id = Column(String, nullable=False)
    action = Column(String, nullable=False)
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
    __table_args__ = (
        Index("ix_bi_dashboards_project_updated", "project_id", "updated_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    layout_json = Column(JSON, nullable=False)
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


# ============================================================
# LLM OPS GATEWAY, COST INTELLIGENCE & AI SECURITY / EVALS (Tasks 4.2, 4.3)
# ============================================================

class OrgProviderKey(Base):
    __tablename__ = "org_provider_keys"
    __table_args__ = (UniqueConstraint("org_id", "provider", name="uq_org_provider_key"),)

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True, index=True)
    provider = Column(String, nullable=False)  # openai, anthropic, gemini, groq, ollama
    encrypted_api_key = Column(Text, nullable=False)
    base_url = Column(String, nullable=True)
    default_model = Column(String, nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)


class OrgLLMBudget(Base):
    __tablename__ = "org_llm_budgets"

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True, unique=True, index=True)
    monthly_budget_usd = Column(Float, default=50.0)
    alert_threshold_pct = Column(Float, default=80.0)
    hard_cap_enabled = Column(Boolean, default=True)
    last_budget_alert_at = Column(DateTime, nullable=True)
    last_budget_alert_period = Column(String, nullable=True)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)


class LLMRequestLog(Base):
    __tablename__ = "llm_request_logs"
    __table_args__ = (
        Index("ix_llm_logs_org_created", "org_id", "created_at"),
    )

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True, index=True)
    project_id = Column(String, nullable=True, index=True)
    project_tag = Column(String, nullable=True, index=True)
    user_id = Column(String, nullable=True)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    estimated_cost_usd = Column(Float, default=0.0)
    latency_ms = Column(Float, default=0.0)
    status = Column(String, default="success")  # success, blocked_security, blocked_budget, error
    security_flags_json = Column(JSON, nullable=True)
    prompt_preview = Column(Text, nullable=True)
    response_preview = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


class LLMEvalRun(Base):
    __tablename__ = "llm_eval_runs"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, nullable=True, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True, index=True)
    name = Column(String, nullable=False)
    provider = Column(String, default="openai")
    model = Column(String, default="gpt-4o-mini")
    total_cases = Column(Integer, default=0)
    exact_match_rate = Column(Float, default=0.0)
    avg_semantic_similarity = Column(Float, default=0.0)
    p95_latency_ms = Column(Float, default=0.0)
    total_cost_usd = Column(Float, default=0.0)
    status = Column(String, default="completed")
    results_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=utc_now)


# ============================================================
# OUTBOUND ALERT CHANNELS (Phase A — Slack / Discord / Webhooks)
# ============================================================

class AlertChannel(Base):
    __tablename__ = "alert_channels"

    id = Column(String, primary_key=True, default=generate_uuid)
    org_id = Column(String, ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True, index=True)
    project_id = Column(String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    name = Column(String, nullable=False)
    channel_type = Column(String, default="slack")  # slack, discord, webhook
    encrypted_url = Column(Text, nullable=False)
    events_json = Column(JSON, nullable=True)       # ["drift", "budget_cap", "retrain_failed"]
    enabled = Column(Boolean, default=True)
    last_triggered_at = Column(DateTime, nullable=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)


# ============================================================
# ONLINE FEATURE STORE VIEWS (Phase C — Redis Feature Cache)
# ============================================================

class OnlineFeatureView(Base):
    __tablename__ = "online_feature_views"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False, index=True)
    org_id = Column(String, ForeignKey("organizations.id"), nullable=True, index=True)
    name = Column(String, nullable=False)
    source_type = Column(String, default="dataset")  # dataset, federation
    source_id = Column(String, nullable=False)
    entity_key = Column(String, nullable=False)
    feature_columns_json = Column(JSON, nullable=True)
    ttl_seconds = Column(Integer, default=86400)
    row_count = Column(Integer, default=0)
    backend_mode = Column(String, default="memory_fallback")  # redis, memory_fallback
    last_sync_ms = Column(Float, default=0.0)
    last_synced_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    project = relationship("Project", back_populates="online_feature_views")
