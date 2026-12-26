"""PERF-02 hot-table composite and foreign-key indexes.

Revision ID: 0007_perf02_hot_table_indexes
Revises: 0006_be05_budget_alert_cooldown
Create Date: 2026-12-26
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0007_perf02_hot_table_indexes"
down_revision: Union[str, None] = "0006_be05_budget_alert_cooldown"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEX_SPECS: list[tuple[str, str, list[str]]] = [
    ("ix_usage_ledgers_org_period_metric", "usage_ledgers", ["org_id", "period_ym", "metric"]),
    ("ix_datasets_project_created", "datasets", ["project_id", "created_at"]),
    ("ix_datasets_project_stage", "datasets", ["project_id", "stage"]),
    ("ix_training_runs_project_started", "training_runs", ["project_id", "started_at"]),
    ("ix_training_runs_project_status", "training_runs", ["project_id", "status"]),
    ("ix_training_runs_dataset_id", "training_runs", ["dataset_id"]),
    ("ix_model_artifacts_run_best", "model_artifacts", ["training_run_id", "is_best"]),
    ("ix_deployments_project_status_stage", "deployments", ["project_id", "status", "stage"]),
    ("ix_deployments_project_created", "deployments", ["project_id", "created_at"]),
    ("ix_deployments_artifact_id", "deployments", ["model_artifact_id"]),
    ("ix_prediction_logs_dep_created", "prediction_logs", ["deployment_id", "created_at"]),
    ("ix_prediction_feedback_dep_created", "prediction_feedback", ["deployment_id", "created_at"]),
    ("ix_drift_reports_dep_created", "drift_reports", ["deployment_id", "created_at"]),
    ("ix_registered_models_project_updated", "registered_models", ["project_id", "updated_at"]),
    ("ix_model_versions_reg_ver", "model_versions", ["registered_model_id", "version"]),
    ("ix_model_versions_project", "model_versions", ["project_id"]),
    ("ix_gov_audit_project_created", "governance_audit_logs", ["project_id", "created_at"]),
    ("ix_bi_dashboards_project_updated", "bi_dashboards", ["project_id", "updated_at"]),
    ("ix_llm_logs_org_created", "llm_request_logs", ["org_id", "created_at"]),
]


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    for idx_name, table_name, columns in _INDEX_SPECS:
        if table_name not in tables:
            continue
        existing = {idx["name"] for idx in inspector.get_indexes(table_name)}
        if idx_name not in existing:
            op.create_index(idx_name, table_name, columns)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    for idx_name, table_name, _ in reversed(_INDEX_SPECS):
        if table_name not in tables:
            continue
        existing = {idx["name"] for idx in inspector.get_indexes(table_name)}
        if idx_name in existing:
            op.drop_index(idx_name, table_name=table_name)
