"""Add employees.consent_withdrawn_at for consent withdrawal."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "20261214_02"
down_revision: str | None = "20261213_01"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "employees",
        sa.Column("consent_withdrawn_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("employees", "consent_withdrawn_at")
