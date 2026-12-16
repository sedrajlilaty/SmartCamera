from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable
from sqlalchemy import select
from sqlalchemy.orm import Session
from backend.models import AttendanceEvent, AttendanceType, Employee, Embedding, AttendanceReceipt, utc_now
from backend.attendance.voting import VoteDecision
from backend.attendance.repository import latest_event
from backend.recognition.cache import EmbeddingCache


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class AttendanceOutcome:
    employee_name: str
    timestamp: datetime
    deduplicated: bool


class AttendanceService:
    def __init__(self, cache: EmbeddingCache, dedup_seconds: int = 120, clock: Callable[[], datetime] = utc_now):
        if dedup_seconds <= 0:
            raise ValueError("Deduplication interval must be positive")
        self.cache = cache
        self.dedup_seconds = dedup_seconds
        self.clock = clock

    def save(self, db: Session, session_id: str, kind: AttendanceType, decision: VoteDecision) -> bool:
        return self.record(db, session_id, kind, decision) is not None

    def record(self, db: Session, session_id: str, kind: AttendanceType, decision: VoteDecision) -> AttendanceOutcome | None:
        with self.cache.mutation(db, invalidate=False):
            db.expire_all()
            employee = db.get(Employee, decision.employee_id)
            if employee is None or not employee.active or employee.consent_withdrawn_at is not None:
                return None
            if db.scalar(select(Embedding.id).where(Embedding.employee_id == employee.id).limit(1)) is None:
                return None
            receipt = db.get(AttendanceReceipt, session_id)
            if receipt is not None:
                event = db.get(AttendanceEvent, receipt.event_id)
                if event.employee_id != employee.id or event.type != kind:
                    return None
                return AttendanceOutcome(employee.name, as_utc(event.timestamp), event.recognition_session_id != session_id)
            now = as_utc(self.clock())
            last = latest_event(db, employee.id)
            duplicate = last is not None and last.type == kind and 0 <= (now - as_utc(last.timestamp)).total_seconds() < self.dedup_seconds
            if duplicate:
                event = last
            else:
                flagged = (last is None and kind == AttendanceType.OUT) or (last is not None and last.type == kind)
                event = AttendanceEvent(employee_id=employee.id, type=kind, timestamp=now, score=decision.score, flagged=flagged, recognition_session_id=session_id)
                db.add(event)
                db.flush()
            db.add(AttendanceReceipt(session_id=session_id, event_id=event.id))
            return AttendanceOutcome(employee.name, as_utc(event.timestamp), duplicate)
