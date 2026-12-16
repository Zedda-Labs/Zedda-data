"""Add online_feature_views table and deployment feature_view columns (Phase C).

Revision ID: 0003_federation_and_feature_store
Revises: 0002_telemetry_tags_alerts_lowcode
Create Date: 2026-12-16
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0003_federation_and_feature_store"
down_revision: Union[str, None] = "0002_telemetry_tags_alerts_lowcode"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "deployments" in existing_tables:
        dep_cols = {c["name"] for c in inspector.get_columns("deployments")}
        if "feature_view_id" not in dep_cols:
            op.add_column("deployments", sa.Column("feature_view_id", sa.String(), nullable=True))
        if "entity_key_column" not in dep_cols:
            op.add_column("deployments", sa.Column("entity_key_column", sa.String(), nullable=True))

    if "online_feature_views" not in existing_tables:
        op.create_table(
            "online_feature_views",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("project_id", sa.String(), sa.ForeignKey("projects.id"), nullable=False),
            sa.Column("org_id", sa.String(), sa.ForeignKey("organizations.id"), nullable=True),
            sa.Column("name", sa.String(), nullable=False),
            sa.Column("source_type", sa.String(), nullable=True, server_default="dataset"),
            sa.Column("source_id", sa.String(), nullable=False),
            sa.Column("entity_key", sa.String(), nullable=False),
            sa.Column("feature_columns_json", sa.JSON(), nullable=True),
            sa.Column("ttl_seconds", sa.Integer(), nullable=True, server_default=sa.text("86400")),
            sa.Column("row_count", sa.Integer(), nullable=True, server_default=sa.text("0")),
            sa.Column("backend_mode", sa.String(), nullable=True, server_default="memory_fallback"),
            sa.Column("last_sync_ms", sa.Float(), nullable=True, server_default=sa.text("0.0")),
            sa.Column("last_synced_at", sa.DateTime(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("updated_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_online_feature_views_project_id", "online_feature_views", ["project_id"])
        op.create_index("ix_online_feature_views_org_id", "online_feature_views", ["org_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "online_feature_views" in existing_tables:
        op.drop_table("online_feature_views")

    if "deployments" in existing_tables:
        dep_cols = {c["name"] for c in inspector.get_columns("deployments")}
        with op.batch_alter_table("deployments") as batch_op:
            if "entity_key_column" in dep_cols:
                batch_op.drop_column("entity_key_column")
            if "feature_view_id" in dep_cols:
                batch_op.drop_column("feature_view_id")
