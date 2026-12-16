import enum
from datetime import datetime, timezone

from sqlalchemy import Boolean, CheckConstraint, DateTime, Enum, Float, ForeignKey, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AttendanceType(str, enum.Enum):
    IN = "in"
    OUT = "out"


class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    consent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consent_withdrawn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    embeddings: Mapped[list["Embedding"]] = relationship(
        back_populates="employee", cascade="all, delete-orphan", passive_deletes=True
    )
    attendance_events: Mapped[list["AttendanceEvent"]] = relationship(back_populates="employee")


class Embedding(Base):
    __tablename__ = "embeddings"
    __table_args__ = (CheckConstraint("length(vector) = 512", name="ck_embeddings_vector_length"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"), nullable=False, index=True
    )
    vector: Mapped[bytes] = mapped_column(LargeBinary(length=512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    employee: Mapped[Employee] = relationship(back_populates="embeddings")

    def __init__(self, **kwargs: object) -> None:
        vector = kwargs.get("vector")
        if not isinstance(vector, bytes) or len(vector) != 128 * 4:
            raise ValueError("vector must contain exactly 128 float32 values as 512 bytes")
        super().__init__(**kwargs)


class AttendanceEvent(Base):
    __tablename__ = "attendance_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    employee_id: Mapped[int] = mapped_column(ForeignKey("employees.id"), nullable=False, index=True)
    type: Mapped[AttendanceType] = mapped_column(
        Enum(AttendanceType, native_enum=False, values_callable=lambda items: [item.value for item in items]),
        nullable=False,
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    recognition_session_id: Mapped[str | None] = mapped_column(String(32), unique=True)
    flagged: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    note: Mapped[str | None] = mapped_column(Text)

    employee: Mapped[Employee] = relationship(back_populates="attendance_events")


class Admin(Base):
    __tablename__ = "admins"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)


class AttendanceReceipt(Base):
    """Durable outcome for a successfully processed session, including duplicates."""
    __tablename__ = "attendance_receipts"
    session_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("attendance_events.id"), nullable=False)
