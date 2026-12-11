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


# ============================================================
# DATASET
# ============================================================

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    format = Column(String, nullable=False)         # csv, excel, parquet, json
    stage = Column(String, default="raw")           # raw, clean, feature
    file_size_bytes = Column(Integer, default=0)
    row_count = Column(Integer, default=0)
    col_count = Column(Integer, default=0)
    storage_key = Column(String, nullable=True)     # S3/MinIO object key
    profile_json = Column(JSON, nullable=True)      # Full profiling results
    cleaning_log_json = Column(JSON, nullable=True) # Applied cleaning steps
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
    storage_key = Column(String, nullable=True)      # S3/MinIO key for .joblib pipeline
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


# ============================================================
# PREDICTION LOG & DRIFT REPORT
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


class DriftReport(Base):
    __tablename__ = "drift_reports"

    id = Column(String, primary_key=True, default=generate_uuid)
    deployment_id = Column(String, ForeignKey("deployments.id"), nullable=False)
    overall_drift_score = Column(Float, default=0.0)
    drift_level = Column(String, default="none")     # none, low, medium, high
    feature_psi_json = Column(JSON, nullable=True)   # Per-feature PSI values
    recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)
