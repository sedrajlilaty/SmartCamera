"""Persist attendance session receipts."""
from alembic import op
import sqlalchemy as sa

revision = "20261216_04"
down_revision = "20261216_03"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("attendance_receipts",
        sa.Column("session_id", sa.String(32), primary_key=True),
        sa.Column("event_id", sa.Integer(), sa.ForeignKey("attendance_events.id"), nullable=False))
    op.execute("INSERT INTO attendance_receipts (session_id, event_id) SELECT recognition_session_id, id FROM attendance_events WHERE recognition_session_id IS NOT NULL")


def downgrade():
    op.drop_table("attendance_receipts")
