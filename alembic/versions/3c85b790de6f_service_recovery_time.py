"""Track a service's recovery separately from its last restart attempt.

Revision ID: 3c85b790de6f
Revises: e2f1a7c93b45
"""

import sqlalchemy as sa

from alembic import op

revision: str = "3c85b790de6f"
down_revision: str | None = "e2f1a7c93b45"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column("services", sa.Column("recovered_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("services", "recovered_at")
