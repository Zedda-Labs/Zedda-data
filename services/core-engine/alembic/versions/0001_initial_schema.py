"""Initial AutoSage Core Engine schema (Milestones 1-4).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-12
"""

from typing import Sequence, Union
from alembic import op
from database import Base
import models.orm_models  # noqa: F401

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind, checkfirst=True)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind, checkfirst=True)

