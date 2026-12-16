"""Add project_tag, alert_channels table, and low-code model artifact overrides.

Revision ID: 0002_telemetry_tags_alerts_lowcode
Revises: 0001_initial_schema
Create Date: 2026-12-15
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0002_telemetry_tags_alerts_lowcode"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "llm_request_logs" in existing_tables:
        llm_cols = {c["name"] for c in inspector.get_columns("llm_request_logs")}
        if "project_tag" not in llm_cols:
            op.add_column("llm_request_logs", sa.Column("project_tag", sa.String(), nullable=True))
            op.create_index("ix_llm_request_logs_project_tag", "llm_request_logs", ["project_tag"])

    if "model_artifacts" in existing_tables:
        art_cols = {c["name"] for c in inspector.get_columns("model_artifacts")}
        if "params_json" not in art_cols:
            op.add_column("model_artifacts", sa.Column("params_json", sa.JSON(), nullable=True))
        if "decision_threshold" not in art_cols:
            op.add_column("model_artifacts", sa.Column("decision_threshold", sa.Float(), nullable=True))
        if "label_map_json" not in art_cols:
            op.add_column("model_artifacts", sa.Column("label_map_json", sa.JSON(), nullable=True))

    if "alert_channels" not in existing_tables:
        op.create_table(
            "alert_channels",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("org_id", sa.String(), sa.ForeignKey("organizations.id"), nullable=True),
            sa.Column("project_id", sa.String(), sa.ForeignKey("projects.id"), nullable=True),
            sa.Column("name", sa.String(), nullable=False),
            sa.Column("channel_type", sa.String(), nullable=True, server_default="slack"),
            sa.Column("encrypted_url", sa.Text(), nullable=False),
            sa.Column("events_json", sa.JSON(), nullable=True),
            sa.Column("enabled", sa.Boolean(), nullable=True, server_default=sa.text("1")),
            sa.Column("last_triggered_at", sa.DateTime(), nullable=True),
            sa.Column("last_error", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_alert_channels_org_id", "alert_channels", ["org_id"])
        op.create_index("ix_alert_channels_project_id", "alert_channels", ["project_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "alert_channels" in existing_tables:
        op.drop_table("alert_channels")

    if "model_artifacts" in existing_tables:
        art_cols = {c["name"] for c in inspector.get_columns("model_artifacts")}
        with op.batch_alter_table("model_artifacts") as batch_op:
            if "label_map_json" in art_cols:
                batch_op.drop_column("label_map_json")
            if "decision_threshold" in art_cols:
                batch_op.drop_column("decision_threshold")
            if "params_json" in art_cols:
                batch_op.drop_column("params_json")

    if "llm_request_logs" in existing_tables:
        llm_cols = {c["name"] for c in inspector.get_columns("llm_request_logs")}
        if "project_tag" in llm_cols:
            with op.batch_alter_table("llm_request_logs") as batch_op:
                batch_op.drop_column("project_tag")
