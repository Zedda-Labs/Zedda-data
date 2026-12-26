"""Phase 2 security & reliability schema additions (invitations, webhook dedup, scheduler leases, governance provenance).

Revision ID: 0004_phase2_security_hardening
Revises: 0003_federation_and_feature_store
Create Date: 2026-12-23
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0004_phase2_security_hardening"
down_revision: Union[str, None] = "0003_federation_and_feature_store"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "org_invitations" not in existing_tables:
        op.create_table(
            "org_invitations",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("org_id", sa.String(), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
            sa.Column("email", sa.String(), nullable=False),
            sa.Column("invited_name", sa.String(), nullable=True),
            sa.Column("role", sa.String(), nullable=False, server_default="data_scientist"),
            sa.Column("invited_by_user_id", sa.String(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("token_hash", sa.String(), nullable=False, unique=True),
            sa.Column("status", sa.String(), nullable=False, server_default="pending"),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("accepted_at", sa.DateTime(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_org_invitations_org_id", "org_invitations", ["org_id"])
        op.create_index("ix_org_invitations_email", "org_invitations", ["email"])
        op.create_index("ix_org_invitations_token_hash", "org_invitations", ["token_hash"], unique=True)

    if "billing_webhook_events" not in existing_tables:
        op.create_table(
            "billing_webhook_events",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("provider", sa.String(), nullable=False),
            sa.Column("event_id", sa.String(), nullable=False),
            sa.Column("event_type", sa.String(), nullable=False),
            sa.Column("org_id", sa.String(), sa.ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True),
            sa.Column("outcome", sa.String(), nullable=False, server_default="processed"),
            sa.Column("processed_at", sa.DateTime(), nullable=True),
            sa.UniqueConstraint("provider", "event_id", name="uq_billing_webhook_provider_event"),
        )
        op.create_index("ix_billing_webhook_events_provider", "billing_webhook_events", ["provider"])
        op.create_index("ix_billing_webhook_events_event_id", "billing_webhook_events", ["event_id"])
        op.create_index("ix_billing_webhook_events_org_id", "billing_webhook_events", ["org_id"])

    if "model_versions" in existing_tables:
        mv_cols = {c["name"] for c in inspector.get_columns("model_versions")}
        if "registered_by" not in mv_cols:
            op.add_column("model_versions", sa.Column("registered_by", sa.String(), nullable=True))

    if "scheduled_jobs" in existing_tables:
        sj_cols = {c["name"] for c in inspector.get_columns("scheduled_jobs")}
        if "locked_by" not in sj_cols:
            op.add_column("scheduled_jobs", sa.Column("locked_by", sa.String(), nullable=True))
        if "locked_until" not in sj_cols:
            op.add_column("scheduled_jobs", sa.Column("locked_until", sa.DateTime(), nullable=True))

    # Normalize historical studio-chat status 'ok' -> 'success' (INT-01)
    if "llm_request_logs" in existing_tables:
        op.execute(sa.text("UPDATE llm_request_logs SET status = 'success' WHERE status = 'ok'"))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "scheduled_jobs" in existing_tables:
        sj_cols = {c["name"] for c in inspector.get_columns("scheduled_jobs")}
        with op.batch_alter_table("scheduled_jobs") as batch_op:
            if "locked_until" in sj_cols:
                batch_op.drop_column("locked_until")
            if "locked_by" in sj_cols:
                batch_op.drop_column("locked_by")

    if "model_versions" in existing_tables:
        mv_cols = {c["name"] for c in inspector.get_columns("model_versions")}
        if "registered_by" in mv_cols:
            with op.batch_alter_table("model_versions") as batch_op:
                batch_op.drop_column("registered_by")

    if "billing_webhook_events" in existing_tables:
        op.drop_table("billing_webhook_events")

    if "org_invitations" in existing_tables:
        op.drop_table("org_invitations")

