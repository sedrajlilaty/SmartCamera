from datetime import datetime, timezone

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sqlalchemy import select, func

from backend.attendance.sessions import SessionManager
from backend.config import Settings
from backend.database import get_db
from backend.kiosk_security import KioskSecurityMiddleware
from backend.models import AttendanceEvent
from backend.recognition.service import (
    RecognitionResult,
    RecognitionStatus,
)
from backend.routers import kiosk


KIOSK_KEY = "a" * 64

HEADERS = {
    "X-Kiosk-Key": KIOSK_KEY,
}

JPEG_HEADERS = {
    **HEADERS,
    "Content-Type": "image/jpeg",
}

FRAME_DATA = b"synthetic-frame"


class FakeClock:

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeRecognitionService:

    def __init__(self):

        self.calls = 0

        self.error = None

        self.callback = None

        self.result = RecognitionResult(
            status=RecognitionStatus.MATCHED,
            employee_id=123,
            score=0.85,
            face_count=1,
        )

    def process_frame(self, db, data):

        self.calls += 1

        if self.callback is not None:
            self.callback()

        if self.error is not None:
            raise self.error

        return self.result


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def manager(clock):

    return SessionManager(
        clock=clock,
        wall_clock=lambda: datetime(
            2026,
            1,
            1,
            tzinfo=timezone.utc,
        ),
    )


@pytest.fixture
def recognition():
    return FakeRecognitionService()


@pytest.fixture
def kiosk_app(
    manager,
    recognition,
    database_harness,
):

    settings = Settings(
        _env_file=None,
        secret_key="x" * 64,
        kiosk_key=KIOSK_KEY,
        kiosk_rate_limit=1000,
    )

    app = FastAPI()

    app.state.recognition_sessions = manager

    app.state.recognition_service = recognition

    app.add_middleware(
        KioskSecurityMiddleware,
        settings=settings,
    )

    app.include_router(kiosk.router)

    def override_db():

        with database_harness.sessions() as session:
            yield session

    app.dependency_overrides[get_db] = override_db

    return app


@pytest.fixture
def kiosk_client(kiosk_app):

    with TestClient(kiosk_app) as client:
        yield client


@pytest.fixture
def session_id(kiosk_client):

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={"attendance_type": "in"},
        headers=HEADERS,
    )

    assert response.status_code == 201

    return response.json()["session_id"]


def submit_frame(client, session_id):

    return client.post(
        f"/api/kiosk/sessions/{session_id}/frames",
        content=FRAME_DATA,
        headers=JPEG_HEADERS,
    )


@pytest.mark.parametrize(
    "attendance_type",
    ["in", "out"],
)
def test_create_session(
    kiosk_client,
    attendance_type,
):

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={
            "attendance_type": attendance_type,
        },
        headers=HEADERS,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["attendance_type"] == attendance_type

    assert data["state"] == "collecting"

    assert data["frames_processed"] == 0

    assert data["session_id"]

    assert response.headers["cache-control"] == "no-store"


def test_invalid_attendance_type(kiosk_client):

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={"attendance_type": "invalid"},
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_extra_session_fields_rejected(kiosk_client):

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={
            "attendance_type": "in",
            "employee_id": 123,
        },
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_missing_attendance_type(kiosk_client):

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={},
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_get_session(
    kiosk_client,
    session_id,
):

    response = kiosk_client.get(
        f"/api/kiosk/sessions/{session_id}",
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert response.json()["session_id"] == session_id


def test_unknown_session(kiosk_client):

    response = kiosk_client.get(
        "/api/kiosk/sessions/unknown",
        headers=HEADERS,
    )

    assert response.status_code == 404


def test_cancel_session(
    kiosk_client,
    session_id,
):

    response = kiosk_client.post(
        f"/api/kiosk/sessions/{session_id}/cancel",
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert response.json()["state"] == "cancelled"


def test_cancel_is_idempotent(
    kiosk_client,
    session_id,
):

    url = f"/api/kiosk/sessions/{session_id}/cancel"

    first = kiosk_client.post(
        url,
        headers=HEADERS,
    )

    second = kiosk_client.post(
        url,
        headers=HEADERS,
    )

    assert first.status_code == 200

    assert second.status_code == 200

    assert first.json() == second.json()


def test_cancel_unknown_session(kiosk_client):

    response = kiosk_client.post(
        "/api/kiosk/sessions/unknown/cancel",
        headers=HEADERS,
    )

    assert response.status_code == 404


def test_expired_session(
    kiosk_client,
    session_id,
    clock,
):

    clock.advance(10)

    response = kiosk_client.get(
        f"/api/kiosk/sessions/{session_id}",
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert response.json()["state"] == "expired"


def test_cannot_cancel_expired_session(
    kiosk_client,
    session_id,
    clock,
):

    clock.advance(10)

    response = kiosk_client.post(
        f"/api/kiosk/sessions/{session_id}/cancel",
        headers=HEADERS,
    )

    assert response.status_code == 409


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/api/kiosk/sessions"),
        ("GET", "/api/kiosk/sessions/example"),
        ("POST", "/api/kiosk/sessions/example/frames"),
        ("POST", "/api/kiosk/sessions/example/cancel"),
    ],
)
def test_endpoints_require_key(
    kiosk_client,
    method,
    path,
):

    response = kiosk_client.request(
        method,
        path,
    )

    assert response.status_code == 401


def test_wrong_key(kiosk_client):

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={"attendance_type": "in"},
        headers={"X-Kiosk-Key": "b" * 64},
    )

    assert response.status_code == 401


def test_valid_frame(
    kiosk_client,
    session_id,
    recognition,
):

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 200

    assert response.json()["frames_processed"] == 1

    assert response.json()["state"] == "collecting"

    assert recognition.calls == 1


def test_frame_response_contains_no_identity(
    kiosk_client,
    session_id,
):

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 200

    assert set(response.json()) == {
        "session_id",
        "attendance_type",
        "state",
        "created_at",
        "expires_at",
        "frames_processed",
    }


@pytest.mark.parametrize(
    "recognition_status",
    [
        RecognitionStatus.UNKNOWN,
        RecognitionStatus.NO_FACE,
        RecognitionStatus.MULTIPLE_FACES,
    ],
)
def test_valid_unrecognized_frame(
    kiosk_client,
    session_id,
    recognition,
    recognition_status,
):

    recognition.result = RecognitionResult(
        status=recognition_status,
    )

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 200

    assert response.json()["frames_processed"] == 1


@pytest.mark.parametrize(
    "content_type",
    [
        "image/png",
        "application/json",
        "application/octet-stream",
        "multipart/form-data",
    ],
)
def test_unsupported_content_type(
    kiosk_client,
    session_id,
    recognition,
    content_type,
):

    response = kiosk_client.post(
        f"/api/kiosk/sessions/{session_id}/frames",
        content=FRAME_DATA,
        headers={
            **HEADERS,
            "Content-Type": content_type,
        },
    )

    assert response.status_code == 415

    assert recognition.calls == 0


def test_invalid_frame(
    kiosk_client,
    session_id,
    recognition,
    manager,
):

    recognition.result = RecognitionResult(
        status=RecognitionStatus.INVALID_FRAME,
    )

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 422

    assert manager.get(session_id).frames_processed == 0


def test_frame_too_large(
    kiosk_client,
    session_id,
    recognition,
):

    recognition.result = RecognitionResult(
        status=RecognitionStatus.FRAME_TOO_LARGE,
    )

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 413


def test_oversized_request_body(
    kiosk_client,
    session_id,
    recognition,
):

    response = kiosk_client.post(
        f"/api/kiosk/sessions/{session_id}/frames",
        content=b"x" * (2 * 1024 * 1024 + 1),
        headers=JPEG_HEADERS,
    )

    assert response.status_code == 413

    assert recognition.calls == 0


def test_frame_rate_limit(
    kiosk_client,
    session_id,
    recognition,
):

    first = submit_frame(
        kiosk_client,
        session_id,
    )

    second = submit_frame(
        kiosk_client,
        session_id,
    )

    assert first.status_code == 200

    assert second.status_code == 429

    assert recognition.calls == 1


def test_frame_rate_boundary(
    kiosk_client,
    session_id,
    clock,
):

    first = submit_frame(
        kiosk_client,
        session_id,
    )

    clock.advance(0.2)

    second = submit_frame(
        kiosk_client,
        session_id,
    )

    assert first.status_code == 200

    assert second.status_code == 200

    assert second.json()["frames_processed"] == 2


def test_frame_for_unknown_session(
    kiosk_client,
    recognition,
):

    response = submit_frame(
        kiosk_client,
        "unknown",
    )

    assert response.status_code == 404

    assert recognition.calls == 0


def test_frame_for_cancelled_session(
    kiosk_client,
    session_id,
    manager,
    recognition,
):

    manager.cancel(session_id)

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 409

    assert recognition.calls == 0


def test_frame_for_expired_session(
    kiosk_client,
    session_id,
    clock,
    recognition,
):

    clock.advance(10)

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 409

    assert recognition.calls == 0


def test_busy_session(
    kiosk_client,
    session_id,
    manager,
    recognition,
):

    token = manager.begin_frame(
        session_id,
    )

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 409

    assert recognition.calls == 0

    manager.finish_frame(
        session_id,
        token,
        processed=False,
    )


def test_service_failure_releases_token(
    kiosk_client,
    session_id,
    recognition,
    clock,
    manager,
):

    recognition.error = RuntimeError(
        "Internal recognition failure",
    )

    first = submit_frame(
        kiosk_client,
        session_id,
    )

    assert first.status_code == 503

    assert manager.get(session_id).frames_processed == 0

    assert "Internal recognition failure" not in first.text

    recognition.error = None

    clock.advance(0.2)

    second = submit_frame(
        kiosk_client,
        session_id,
    )

    assert second.status_code == 200

    assert second.json()["frames_processed"] == 1


def test_invalid_frame_releases_token(
    kiosk_client,
    session_id,
    recognition,
    clock,
):

    valid_result = recognition.result

    recognition.result = RecognitionResult(
        status=RecognitionStatus.INVALID_FRAME,
    )

    first = submit_frame(
        kiosk_client,
        session_id,
    )

    assert first.status_code == 422

    clock.advance(0.2)

    recognition.result = valid_result

    second = submit_frame(
        kiosk_client,
        session_id,
    )

    assert second.status_code == 200

    assert second.json()["frames_processed"] == 1


def test_cancel_during_processing(
    kiosk_client,
    session_id,
    recognition,
    manager,
):

    recognition.callback = lambda: manager.cancel(
        session_id,
    )

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 409

    assert manager.get(session_id).state == "cancelled"

    assert manager.get(session_id).frames_processed == 0


def test_expire_during_processing(
    kiosk_client,
    session_id,
    recognition,
    clock,
    manager,
):

    recognition.callback = lambda: clock.advance(10)

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 409

    assert manager.get(session_id).state == "expired"

    assert manager.get(session_id).frames_processed == 0


def test_session_capacity(
    kiosk_client,
    kiosk_app,
):

    kiosk_app.state.recognition_sessions = SessionManager(
        max_sessions=1,
    )

    first = kiosk_client.post(
        "/api/kiosk/sessions",
        json={"attendance_type": "in"},
        headers=HEADERS,
    )

    second = kiosk_client.post(
        "/api/kiosk/sessions",
        json={"attendance_type": "in"},
        headers=HEADERS,
    )

    assert first.status_code == 201

    assert second.status_code == 503


def test_missing_session_manager(
    kiosk_client,
    kiosk_app,
):

    del kiosk_app.state.recognition_sessions

    response = kiosk_client.post(
        "/api/kiosk/sessions",
        json={"attendance_type": "in"},
        headers=HEADERS,
    )

    assert response.status_code == 503


def test_missing_recognition_service(
    kiosk_client,
    kiosk_app,
    session_id,
):

    del kiosk_app.state.recognition_service

    response = submit_frame(
        kiosk_client,
        session_id,
    )

    assert response.status_code == 503


def test_recognition_does_not_create_attendance(
    kiosk_client,
    session_id,
    clock,
    db,
):

    for _ in range(10):

        response = submit_frame(
            kiosk_client,
            session_id,
        )

        assert response.status_code == 200

        clock.advance(0.2)

    count = db.scalar(
        select(func.count())
        .select_from(AttendanceEvent)
    )

    assert count == 0

    assert response.json()["state"] == "collecting"

    assert response.json()["frames_processed"] == 10