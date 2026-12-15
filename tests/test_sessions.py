
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from backend.attendance.sessions import (
    FrameRateError,
    InvalidSessionStateError,
    SessionBusyError,
    SessionCapacityError,
    SessionManager,
    SessionNotFoundError,
    SessionState,
)
from backend.models import AttendanceType


class FakeClock:

    def __init__(self):
        self.now = 0.0

        self.start = datetime(
            2026, 1, 1,
            tzinfo=timezone.utc,
        )

    def monotonic(self):
        return self.now

    def utcnow(self):
        return self.start + timedelta(
            seconds=self.now
        )

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def manager(clock):
    return SessionManager(
        clock=clock.monotonic,
        wall_clock=clock.utcnow,
    )


@pytest.fixture
def session(manager):
    return manager.create(
        AttendanceType.IN
    )


def process_frame(manager, session_id):
    token = manager.begin_frame(
        session_id
    )

    return manager.finish_frame(
        session_id,
        token,
    )


def test_create_session(manager):
    session = manager.create(
        AttendanceType.IN
    )

    assert session.session_id
    assert session.state == SessionState.COLLECTING
    assert session.attendance_type == AttendanceType.IN
    assert session.frames_processed == 0


def test_create_out_session(manager):
    session = manager.create(
        AttendanceType.OUT
    )

    assert session.attendance_type == AttendanceType.OUT


def test_session_ids_are_unique(manager):
    first = manager.create(AttendanceType.IN)
    second = manager.create(AttendanceType.IN)

    assert first.session_id != second.session_id


def test_invalid_attendance_type(manager):
    with pytest.raises(ValueError):
        manager.create("invalid")


def test_session_timestamps(manager, clock):
    session = manager.create(
        AttendanceType.IN
    )

    assert session.created_at == clock.utcnow()

    assert (
        session.expires_at
        - session.created_at
    ).total_seconds() == 10


def test_get_existing_session(manager, session):
    result = manager.get(
        session.session_id
    )

    assert result == session


def test_unknown_session(manager):
    with pytest.raises(SessionNotFoundError):
        manager.get("unknown")


def test_snapshot_is_immutable(session):
    with pytest.raises(FrozenInstanceError):
        session.frames_processed = 100


def test_snapshot_is_independent(manager, session):
    updated = process_frame(
        manager,
        session.session_id,
    )

    assert session.frames_processed == 0
    assert updated.frames_processed == 1


def test_session_not_expired_before_deadline(
    manager, session, clock,
):
    clock.advance(9.9)

    result = manager.get(
        session.session_id
    )

    assert result.state == SessionState.COLLECTING


def test_session_expires_at_deadline(
    manager, session, clock,
):
    clock.advance(10)

    result = manager.get(
        session.session_id
    )

    assert result.state == SessionState.EXPIRED


def test_cancel_session(manager, session):
    result = manager.cancel(
        session.session_id
    )

    assert result.state == SessionState.CANCELLED


def test_cancel_is_idempotent(manager, session):
    first = manager.cancel(
        session.session_id
    )

    second = manager.cancel(
        session.session_id
    )

    assert first == second


def test_expired_session_cannot_be_cancelled(
    manager, session, clock,
):
    clock.advance(10)

    with pytest.raises(InvalidSessionStateError):
        manager.cancel(session.session_id)


def test_begin_frame_returns_token(manager, session):
    token = manager.begin_frame(
        session.session_id
    )

    assert isinstance(token, str)
    assert token


def test_finish_frame_increments_count(manager, session):
    result = process_frame(
        manager,
        session.session_id,
    )

    assert result.frames_processed == 1


def test_failed_frame_does_not_increment_count(
    manager, session,
):
    token = manager.begin_frame(
        session.session_id
    )

    result = manager.finish_frame(
        session.session_id,
        token,
        processed=False,
    )

    assert result.frames_processed == 0


def test_failed_frame_releases_processing_slot(
    manager, session, clock,
):
    token = manager.begin_frame(
        session.session_id
    )

    manager.finish_frame(
        session.session_id,
        token,
        processed=False,
    )

    clock.advance(0.2)

    new_token = manager.begin_frame(
        session.session_id
    )

    assert new_token != token


def test_invalid_processing_token(manager, session):
    manager.begin_frame(
        session.session_id
    )

    with pytest.raises(InvalidSessionStateError):
        manager.finish_frame(
            session.session_id,
            "wrong-token",
        )


def test_frame_cannot_finish_twice(manager, session):
    token = manager.begin_frame(
        session.session_id
    )

    manager.finish_frame(
        session.session_id,
        token,
    )

    with pytest.raises(InvalidSessionStateError):
        manager.finish_frame(
            session.session_id,
            token,
        )


def test_parallel_frame_is_rejected(manager, session):
    manager.begin_frame(
        session.session_id
    )

    with pytest.raises(SessionBusyError):
        manager.begin_frame(
            session.session_id
        )


def test_frame_rate_limit(manager, session, clock):
    process_frame(
        manager,
        session.session_id,
    )

    clock.advance(0.1)

    with pytest.raises(FrameRateError):
        manager.begin_frame(
            session.session_id
        )


def test_frame_rate_boundary(manager, session, clock):
    process_frame(
        manager,
        session.session_id,
    )

    clock.advance(0.2)

    result = process_frame(
        manager,
        session.session_id,
    )

    assert result.frames_processed == 2


def test_cancelled_session_rejects_frames(
    manager, session,
):
    manager.cancel(
        session.session_id
    )

    with pytest.raises(InvalidSessionStateError):
        manager.begin_frame(
            session.session_id
        )


def test_expired_session_rejects_frames(
    manager, session, clock,
):
    clock.advance(10)

    with pytest.raises(InvalidSessionStateError):
        manager.begin_frame(
            session.session_id
        )


def test_cancel_during_frame_processing(
    manager, session,
):
    token = manager.begin_frame(
        session.session_id
    )

    manager.cancel(
        session.session_id
    )

    with pytest.raises(InvalidSessionStateError):
        manager.finish_frame(
            session.session_id,
            token,
        )

    result = manager.get(
        session.session_id
    )

    assert result.state == SessionState.CANCELLED
    assert result.frames_processed == 0


def test_expiration_during_frame_processing(
    manager, session, clock,
):
    token = manager.begin_frame(
        session.session_id
    )

    clock.advance(10)

    with pytest.raises(InvalidSessionStateError):
        manager.finish_frame(
            session.session_id,
            token,
        )

    result = manager.get(
        session.session_id
    )

    assert result.state == SessionState.EXPIRED
    assert result.frames_processed == 0


def test_sessions_are_isolated(manager):
    first = manager.create(AttendanceType.IN)
    second = manager.create(AttendanceType.OUT)

    process_frame(
        manager,
        first.session_id,
    )

    assert manager.get(
        first.session_id
    ).frames_processed == 1

    assert manager.get(
        second.session_id
    ).frames_processed == 0


def test_mark_pending(manager, session):
    process_frame(
        manager,
        session.session_id,
    )

    result = manager.mark_pending(
        session.session_id
    )

    assert result.state == SessionState.PENDING


def test_pending_requires_processed_frame(
    manager, session,
):
    with pytest.raises(InvalidSessionStateError):
        manager.mark_pending(
            session.session_id
        )


def test_pending_rejects_new_frames(
    manager, session,
):
    process_frame(
        manager,
        session.session_id,
    )

    manager.mark_pending(
        session.session_id
    )

    with pytest.raises(InvalidSessionStateError):
        manager.begin_frame(
            session.session_id
        )


def test_pending_cannot_be_set_twice(
    manager, session,
):
    process_frame(
        manager,
        session.session_id,
    )

    manager.mark_pending(
        session.session_id
    )

    with pytest.raises(InvalidSessionStateError):
        manager.mark_pending(
            session.session_id
        )


def test_pending_has_separate_deadline(
    manager, session, clock,
):
    clock.advance(9)

    process_frame(
        manager,
        session.session_id,
    )

    result = manager.mark_pending(
        session.session_id
    )

    assert result.expires_at == (
        clock.utcnow()
        + timedelta(seconds=5)
    )

    clock.advance(2)

    assert manager.get(
        session.session_id
    ).state == SessionState.PENDING


def test_pending_session_expires(
    manager, session, clock,
):
    process_frame(
        manager,
        session.session_id,
    )

    manager.mark_pending(
        session.session_id
    )

    clock.advance(5)

    assert manager.get(
        session.session_id
    ).state == SessionState.EXPIRED


def test_pending_session_can_be_cancelled(
    manager, session,
):
    process_frame(
        manager,
        session.session_id,
    )

    manager.mark_pending(
        session.session_id
    )

    result = manager.cancel(
        session.session_id
    )

    assert result.state == SessionState.CANCELLED


def test_pending_rejected_while_processing(
    manager, session, clock,
):
    process_frame(
        manager,
        session.session_id,
    )

    clock.advance(0.2)

    manager.begin_frame(
        session.session_id
    )

    with pytest.raises(SessionBusyError):
        manager.mark_pending(
            session.session_id
        )


def test_cancelled_session_retention(
    manager, session, clock,
):
    manager.cancel(
        session.session_id
    )

    clock.advance(59)

    assert manager.get(
        session.session_id
    ).state == SessionState.CANCELLED

    clock.advance(1)

    with pytest.raises(SessionNotFoundError):
        manager.get(
            session.session_id
        )


def test_expired_session_cleanup(
    manager, session, clock,
):
    clock.advance(10)

    manager.get(
        session.session_id
    )

    clock.advance(60)

    with pytest.raises(SessionNotFoundError):
        manager.get(
            session.session_id
        )


def test_session_capacity(clock):
    manager = SessionManager(
        max_sessions=2,
        clock=clock.monotonic,
        wall_clock=clock.utcnow,
    )

    manager.create(AttendanceType.IN)
    manager.create(AttendanceType.OUT)

    with pytest.raises(SessionCapacityError):
        manager.create(AttendanceType.IN)


def test_capacity_recovered_after_cleanup(clock):
    manager = SessionManager(
        max_sessions=1,
        retention_seconds=10,
        clock=clock.monotonic,
        wall_clock=clock.utcnow,
    )

    session = manager.create(
        AttendanceType.IN
    )

    manager.cancel(
        session.session_id
    )

    clock.advance(10)

    new_session = manager.create(
        AttendanceType.OUT
    )

    assert new_session.session_id != session.session_id


@pytest.mark.parametrize(
    "setting",
    [
        "session_seconds",
        "frames_per_second",
        "confirmation_seconds",
        "retention_seconds",
        "max_sessions",
    ],
)
def test_invalid_manager_configuration(setting):
    with pytest.raises(ValueError):
        SessionManager(
            **{setting: 0}
        )


def test_concurrent_frame_reservation(
    manager, session,
):
    barrier = Barrier(8)

    def reserve():
        barrier.wait(timeout=5)

        try:
            manager.begin_frame(
                session.session_id
            )

            return True

        except SessionBusyError:
            return False

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:

        results = list(
            executor.map(
                lambda _: reserve(),
                range(8),
            )
        )

    assert results.count(True) == 1
    assert results.count(False) == 7


def test_concurrent_session_creation(clock):
    manager = SessionManager(
        max_sessions=4,
        clock=clock.monotonic,
        wall_clock=clock.utcnow,
    )

    barrier = Barrier(8)

    def create():
        barrier.wait(timeout=5)

        try:
            return manager.create(
                AttendanceType.IN
            ).session_id

        except SessionCapacityError:
            return None

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:

        results = list(
            executor.map(
                lambda _: create(),
                range(8),
            )
        )

    created = [
        result
        for result in results
        if result is not None
    ]

    assert len(created) == 4
    assert len(set(created)) == 4
    assert results.count(None) == 4
