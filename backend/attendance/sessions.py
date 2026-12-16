from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from threading import RLock
from time import monotonic
from uuid import uuid4

from backend.models import AttendanceType
from backend.attendance.service import AttendanceOutcome
from backend.attendance.voting import VotingConfig, SlidingWindowVoting, VoteDecision, result_to_vote
from backend.recognition.service import RecognitionResult


class SessionState(StrEnum):
    COLLECTING = "collecting"
    PENDING = "pending"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


TERMINAL_STATES = frozenset({
    SessionState.CONFIRMED,
    SessionState.CANCELLED,
    SessionState.EXPIRED,
})


class SessionError(Exception):
    """Base exception for recognition sessions."""


class SessionNotFoundError(SessionError):
    """Raised when a session does not exist."""


class InvalidSessionStateError(SessionError):
    """Raised when an operation is not allowed."""


class SessionCapacityError(SessionError):
    """Raised when the session store reaches capacity."""


class FrameRateError(SessionError):
    """Raised when frames arrive too quickly."""


class SessionBusyError(SessionError):
    """Raised when a frame is already being processed."""


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """Immutable public representation of a session."""

    session_id: str
    attendance_type: AttendanceType
    state: SessionState
    created_at: datetime
    expires_at: datetime
    frames_processed: int
    employee_name: str | None = None
    attendance_timestamp: datetime | None = None
    deduplicated: bool | None = None


@dataclass(slots=True)
class RecognitionSession:
    """Internal mutable recognition session."""

    session_id: str
    attendance_type: AttendanceType

    created_at: datetime
    expires_at: datetime

    deadline: float

    state: SessionState = SessionState.COLLECTING

    frames_processed: int = 0

    last_frame_at: float | None = None

    processing_token: str | None = None

    terminal_at: float | None = None
    voting: SlidingWindowVoting | None = None
    decision: VoteDecision | None = None
    outcome: AttendanceOutcome | None = None

    def snapshot(self) -> SessionSnapshot:
        return SessionSnapshot(
            session_id=self.session_id,
            attendance_type=self.attendance_type,
            state=self.state,
            created_at=self.created_at,
            expires_at=self.expires_at,
            frames_processed=self.frames_processed,
            employee_name=self.outcome.employee_name if self.outcome else None,
            attendance_timestamp=self.outcome.timestamp if self.outcome else None,
            deduplicated=self.outcome.deduplicated if self.outcome else None,
        )


class SessionManager:
    """Thread-safe in-memory recognition session manager."""

    def __init__(
        self,
        session_seconds: int = 10,
        frames_per_second: int = 5,
        confirmation_seconds: int = 5,
        retention_seconds: int = 60,
        max_sessions: int = 128,
        clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], datetime] | None = None,
        voting_config: VotingConfig | None = None,
    ) -> None:

        if min(
            session_seconds,
            frames_per_second,
            confirmation_seconds,
            retention_seconds,
            max_sessions,
        ) <= 0:
            raise ValueError(
                "Session settings must be positive"
            )

        self._voting_config = voting_config
        self._session_seconds = session_seconds

        self._frame_interval = (
            1.0 / frames_per_second
        )

        self._confirmation_seconds = (
            confirmation_seconds
        )

        self._retention_seconds = retention_seconds

        self._max_sessions = max_sessions

        self._clock = clock

        self._wall_clock = (
            wall_clock
            if wall_clock is not None
            else lambda: datetime.now(timezone.utc)
        )

        self._sessions: dict[
            str, RecognitionSession
        ] = {}

        self._lock = RLock()

    def _set_terminal(
        self,
        session: RecognitionSession,
        state: SessionState,
        now: float,
    ) -> None:

        session.state = state
        session.terminal_at = now
        session.processing_token = None
        session.voting = None
        session.decision = None

    def _expire(
        self,
        session: RecognitionSession,
        now: float,
    ) -> None:

        if session.state in TERMINAL_STATES:
            return

        if session.state == SessionState.PENDING and session.decision is not None:
            if now < session.deadline + self._retention_seconds:
                return
        if now >= session.deadline:
            self._set_terminal(
                session,
                SessionState.EXPIRED,
                now,
            )

    def _cleanup(self, now: float) -> None:

        removable = []

        for session_id, session in self._sessions.items():

            self._expire(session, now)

            if (
                session.terminal_at is not None
                and now - session.terminal_at
                >= self._retention_seconds
            ):
                removable.append(session_id)

        for session_id in removable:
            del self._sessions[session_id]

    def _get_session(
        self,
        session_id: str,
        now: float,
    ) -> RecognitionSession:

        self._cleanup(now)

        session = self._sessions.get(session_id)

        if session is None:
            raise SessionNotFoundError(
                "Recognition session not found"
            )

        return session

    def create(
        self,
        attendance_type: AttendanceType,
    ) -> SessionSnapshot:

        if not isinstance(
            attendance_type,
            AttendanceType,
        ):
            raise ValueError(
                "Invalid attendance type"
            )

        with self._lock:

            now = self._clock()

            self._cleanup(now)

            if len(self._sessions) >= self._max_sessions:
                raise SessionCapacityError(
                    "Session capacity reached"
                )

            created_at = self._wall_clock()

            session = RecognitionSession(
                session_id=uuid4().hex,
                voting=SlidingWindowVoting(self._voting_config) if self._voting_config else None,
                attendance_type=attendance_type,
                created_at=created_at,
                expires_at=(
                    created_at
                    + timedelta(
                        seconds=self._session_seconds
                    )
                ),
                deadline=(
                    now + self._session_seconds
                ),
            )

            self._sessions[
                session.session_id
            ] = session

            return session.snapshot()

    def get(
        self,
        session_id: str,
    ) -> SessionSnapshot:

        with self._lock:

            session = self._get_session(
                session_id,
                self._clock(),
            )

            return session.snapshot()

    def cancel(
        self,
        session_id: str,
    ) -> SessionSnapshot:

        with self._lock:

            now = self._clock()

            session = self._get_session(
                session_id,
                now,
            )

            if session.state == SessionState.PENDING and session.decision is not None and now >= session.deadline:
                raise InvalidSessionStateError("Cancellation window closed")
            if session.state == SessionState.CANCELLED:
                return session.snapshot()

            if session.state in TERMINAL_STATES:
                raise InvalidSessionStateError(
                    "Session cannot be cancelled"
                )

            self._set_terminal(
                session,
                SessionState.CANCELLED,
                now,
            )

            return session.snapshot()

    def begin_frame(
        self,
        session_id: str,
    ) -> str:

        with self._lock:

            now = self._clock()

            session = self._get_session(
                session_id,
                now,
            )

            if session.state != SessionState.COLLECTING:
                raise InvalidSessionStateError(
                    "Session is not collecting frames"
                )

            if session.processing_token is not None:
                raise SessionBusyError(
                    "A frame is already being processed"
                )

            if session.last_frame_at is not None:

                elapsed = (
                    now - session.last_frame_at
                )

                if elapsed + 1e-9 < self._frame_interval:
                    raise FrameRateError(
                        "Frames are arriving too quickly"
                    )

            token = uuid4().hex

            session.processing_token = token
            session.last_frame_at = now

            return token

    def finish_frame(
        self,
        session_id: str,
        token: str,
        *,
        processed: bool = True,
        result: RecognitionResult | None = None,
    ) -> SessionSnapshot:

        with self._lock:

            session = self._get_session(
                session_id,
                self._clock(),
            )

            if session.state != SessionState.COLLECTING:
                raise InvalidSessionStateError(
                    "Session is no longer collecting frames"
                )

            if session.processing_token != token:
                raise InvalidSessionStateError(
                    "Invalid frame processing token"
                )

            session.processing_token = None

            if processed:
                session.frames_processed += 1
                if session.voting is not None and result is not None:
                    vote = result_to_vote(result, self._voting_config.threshold)
                    if vote is not None:
                        decision = session.voting.add_vote(vote)
                        if decision is not None:
                            session.decision = decision
                            self.mark_pending(session_id)

            return session.snapshot()

    def mark_pending(
        self,
        session_id: str,
    ) -> SessionSnapshot:

        with self._lock:

            now = self._clock()

            session = self._get_session(
                session_id,
                now,
            )

            if session.state != SessionState.COLLECTING:
                raise InvalidSessionStateError(
                    "Session cannot become pending"
                )

            if session.processing_token is not None:
                raise SessionBusyError(
                    "A frame is still being processed"
                )

            if session.frames_processed == 0:
                raise InvalidSessionStateError(
                    "No frames have been processed"
                )

            session.state = SessionState.PENDING

            session.deadline = (
                now + self._confirmation_seconds
            )

            session.expires_at = (
                self._wall_clock()
                + timedelta(
                    seconds=self._confirmation_seconds
                )
            )

            return session.snapshot()


    def finalize(self, session_id: str, save: Callable[[str, AttendanceType, VoteDecision], bool | AttendanceOutcome | None]) -> SessionSnapshot:
        """Serialize cancellation and persistence; retry safely on database failure."""
        with self._lock:
            now = self._clock()
            session = self._get_session(session_id, now)
            if session.state == SessionState.CONFIRMED:
                return session.snapshot()
            if session.state != SessionState.PENDING or session.decision is None or now < session.deadline:
                raise InvalidSessionStateError("Session is not ready for finalization")
            saved = save(session.session_id, session.attendance_type, session.decision)
            if isinstance(saved, AttendanceOutcome):
                session.outcome = saved
            self._set_terminal(session, SessionState.CONFIRMED if saved else SessionState.CANCELLED, now)
            return session.snapshot()

    def ready_sessions(self) -> list[str]:
        with self._lock:
            now = self._clock()
            self._cleanup(now)
            return [s.session_id for s in self._sessions.values()
                    if s.state == SessionState.PENDING and s.decision is not None and now >= s.deadline]
