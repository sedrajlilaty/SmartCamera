import logging
from backend.attendance.sessions import SessionManager, SessionError
from backend.attendance.service import AttendanceService
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)


def finalize_ready(manager: SessionManager, service: AttendanceService, sessions: sessionmaker) -> None:
    """Use a fresh transaction per ready session; retry transient failures on the next tick."""
    for session_id in manager.ready_sessions():
        try:
            with sessions() as db:
                manager.finalize(session_id, lambda sid, kind, decision: service.record(db, sid, kind, decision))
        except SessionError:
            continue
        except Exception:
            logger.warning("Attendance finalization failed; retry pending")
