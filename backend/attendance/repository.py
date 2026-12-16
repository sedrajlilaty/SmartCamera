from sqlalchemy import select
from sqlalchemy.orm import Session
from backend.models import AttendanceEvent, AttendanceType


def latest_event(db: Session, employee_id: int, kind: AttendanceType | None = None) -> AttendanceEvent | None:
    query = select(AttendanceEvent).where(AttendanceEvent.employee_id == employee_id)
    if kind is not None:
        query = query.where(AttendanceEvent.type == kind)
    return db.scalar(query.order_by(AttendanceEvent.timestamp.desc(), AttendanceEvent.id.desc()).limit(1))
