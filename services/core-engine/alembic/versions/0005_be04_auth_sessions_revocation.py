"""BE-04 auth sessions, refresh rotation families, and JWT JTI revocation table.

Revision ID: 0005_be04_auth_sessions_revocation
Revises: 0004_phase2_security_hardening
Create Date: 2026-12-26
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0005_be04_auth_sessions_revocation"
down_revision: Union[str, None] = "0004_phase2_security_hardening"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "auth_sessions" not in existing_tables:
        op.create_table(
            "auth_sessions",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("family_id", sa.String(), nullable=False),
            sa.Column("refresh_token_hash", sa.String(), nullable=False, unique=True),
            sa.Column("access_jti", sa.String(), nullable=False),
            sa.Column("org_id", sa.String(), sa.ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True),
            sa.Column("role", sa.String(), nullable=False, server_default="admin"),
            sa.Column("expires_at", sa.DateTime(), nullable=False),
            sa.Column("revoked_at", sa.DateTime(), nullable=True),
            sa.Column("replaced_by_session_id", sa.String(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"])
        op.create_index("ix_auth_sessions_family_id", "auth_sessions", ["family_id"])
        op.create_index("ix_auth_sessions_refresh_token_hash", "auth_sessions", ["refresh_token_hash"], unique=True)
        op.create_index("ix_auth_sessions_access_jti", "auth_sessions", ["access_jti"])

    if "revoked_tokens" not in existing_tables:
        op.create_table(
            "revoked_tokens",
            sa.Column("jti", sa.String(), primary_key=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=True),
            sa.Column("expires_at", sa.DateTime(), nullable=True),
            sa.Column("revoked_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_revoked_tokens_user_id", "revoked_tokens", ["user_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "revoked_tokens" in existing_tables:
        op.drop_table("revoked_tokens")
    if "auth_sessions" in existing_tables:
        op.drop_table("auth_sessions")
