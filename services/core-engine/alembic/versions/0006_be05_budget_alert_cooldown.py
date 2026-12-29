"""BE-05 persistent LLM budget alert cooldown columns.

Revision ID: 0006_be05_budget_alert_cooldown
Revises: 0005_be04_auth_sessions_revocation
Create Date: 2026-12-26
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0006_be05_budget_alert_cooldown"
down_revision: Union[str, None] = "0005_be04_auth_sessions_revocation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "org_llm_budgets" in set(inspector.get_table_names()):
        cols = {c["name"] for c in inspector.get_columns("org_llm_budgets")}
        if "last_budget_alert_at" not in cols:
            op.add_column("org_llm_budgets", sa.Column("last_budget_alert_at", sa.DateTime(), nullable=True))
        if "last_budget_alert_period" not in cols:
            op.add_column("org_llm_budgets", sa.Column("last_budget_alert_period", sa.String(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "org_llm_budgets" in set(inspector.get_table_names()):
        cols = {c["name"] for c in inspector.get_columns("org_llm_budgets")}
        with op.batch_alter_table("org_llm_budgets") as batch_op:
            if "last_budget_alert_period" in cols:
                batch_op.drop_column("last_budget_alert_period")
            if "last_budget_alert_at" in cols:
                batch_op.drop_column("last_budget_alert_at")
