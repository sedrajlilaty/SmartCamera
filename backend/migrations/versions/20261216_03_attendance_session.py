"""Add durable attendance idempotency key."""
from alembic import op
import sqlalchemy as sa
revision = "20261216_03"
down_revision = "20261214_02"
branch_labels = None
depends_on = None

def upgrade():
    with op.batch_alter_table("attendance_events") as batch:
        batch.add_column(sa.Column("recognition_session_id", sa.String(32), nullable=True))
        batch.create_unique_constraint("uq_attendance_recognition_session", ["recognition_session_id"])

def downgrade():
    with op.batch_alter_table("attendance_events") as batch:
        batch.drop_constraint("uq_attendance_recognition_session", type_="unique")
        batch.drop_column("recognition_session_id")
