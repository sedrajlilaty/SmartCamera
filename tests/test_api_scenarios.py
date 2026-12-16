import logging
import re
import struct
from collections.abc import Callable
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from backend.models import Admin, AttendanceEvent, AttendanceType, Embedding, Employee
from backend.security import hash_password


FRONTEND_ORIGIN = "http://test-frontend.local"
VALID_CONSENT = "2026-12-13T09:30:00+03:00"


def _login(client: TestClient, username: str, password: str):
    return client.post("/api/auth/login", json={"username": username, "password": password})


def _create_employee(client: TestClient, name: str = "Fake Employee") -> int:
    response = client.post(
        "/api/employees",
        json={"name": name, "consent_at": VALID_CONSENT},
    )
    assert response.status_code == 201
    return int(response.json()["id"])


def test_scenario_01_employees_require_login(client: TestClient) -> None:
    assert client.get("/api/employees").status_code == 401


def test_scenario_02_login_error_does_not_enumerate_users(
    client: TestClient, admin: Admin
) -> None:
    wrong_password = _login(client, admin.username, "fake-wrong-value")
    unknown_user = _login(client, "unknown-fake-user", "fake-wrong-value")

    assert wrong_password.status_code == 401
    assert unknown_user.status_code == 401
    assert wrong_password.json() == unknown_user.json()


def test_scenario_03_login_cookie_security_and_expiry(
    client_factory: Callable[..., TestClient], admin: Admin, fake_password: str
) -> None:
    insecure_client = client_factory(cookie_secure=False)
    insecure_response = _login(insecure_client, admin.username, fake_password)
    insecure_cookie = insecure_response.headers["set-cookie"]

    assert insecure_response.status_code == 200
    assert "HttpOnly" in insecure_cookie
    assert "SameSite=lax" in insecure_cookie
    assert "Secure" not in insecure_cookie
    max_age = re.search(r"Max-Age=(\d+)", insecure_cookie)
    assert max_age is not None
    assert int(max_age.group(1)) == 5 * 60

    secure_client = client_factory(cookie_secure=True)
    secure_response = _login(secure_client, admin.username, fake_password)
    assert secure_response.status_code == 200
    assert "Secure" in secure_response.headers["set-cookie"]


def test_scenario_04_current_admin_after_login(
    authenticated_client: TestClient, admin: Admin
) -> None:
    response = authenticated_client.get("/api/auth/me")

    assert response.status_code == 200
    assert response.json()["username"] == admin.username


def test_scenario_05_employee_requires_consent(authenticated_client: TestClient) -> None:
    response = authenticated_client.post("/api/employees", json={"name": "Fake Employee"})

    assert response.status_code == 422


def test_scenario_06_employee_consent_requires_timezone(
    authenticated_client: TestClient,
) -> None:
    response = authenticated_client.post(
        "/api/employees",
        json={"name": "Fake Employee", "consent_at": "2026-12-13T09:30:00"},
    )

    assert response.status_code == 422


def test_scenario_07_create_employee_returns_id(authenticated_client: TestClient) -> None:
    employee_id = _create_employee(authenticated_client)

    assert employee_id > 0


def test_scenario_08_list_get_and_unknown_employee(authenticated_client: TestClient) -> None:
    employee_id = _create_employee(authenticated_client)

    listed = authenticated_client.get("/api/employees")
    fetched = authenticated_client.get(f"/api/employees/{employee_id}")
    missing = authenticated_client.get("/api/employees/999999")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [employee_id]
    assert fetched.status_code == 200
    assert fetched.json()["id"] == employee_id
    assert missing.status_code == 404


def test_scenario_09_patch_name_and_active(authenticated_client: TestClient) -> None:
    employee_id = _create_employee(authenticated_client)

    renamed = authenticated_client.patch(
        f"/api/employees/{employee_id}", json={"name": "Renamed Fake Employee"}
    )
    deactivated = authenticated_client.patch(
        f"/api/employees/{employee_id}", json={"active": False}
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Renamed Fake Employee"
    assert deactivated.status_code == 200
    assert deactivated.json()["active"] is False


def test_scenario_10_api_delete_cascades_fake_embeddings(
    authenticated_client: TestClient, db: Session, database_harness
) -> None:
    employee_id = _create_employee(authenticated_client)
    fake_vector_one = struct.pack("<128f", *([0.25] * 128))
    fake_vector_two = struct.pack("<128f", *([0.75] * 128))
    db.add_all(
        [
            Embedding(employee_id=employee_id, vector=fake_vector_one),
            Embedding(employee_id=employee_id, vector=fake_vector_two),
        ]
    )
    db.commit()

    with database_harness.engine.connect() as first_connection:
        with database_harness.engine.connect() as second_connection:
            assert first_connection.scalar(text("PRAGMA foreign_keys")) == 1
            assert second_connection.scalar(text("PRAGMA foreign_keys")) == 1

    response = authenticated_client.delete(f"/api/employees/{employee_id}")
    db.expire_all()
    remaining = db.scalar(
        select(func.count()).select_from(Embedding).where(Embedding.employee_id == employee_id)
    )
    assert response.status_code == 204
    assert remaining == 0


def test_scenario_11_deleted_employee_is_missing(authenticated_client: TestClient) -> None:
    employee_id = _create_employee(authenticated_client)
    assert authenticated_client.delete(f"/api/employees/{employee_id}").status_code == 204

    assert authenticated_client.get(f"/api/employees/{employee_id}").status_code == 404


def test_scenario_12_logout_revokes_old_cookie(
    authenticated_client: TestClient,
) -> None:
    old_cookie = authenticated_client.cookies.get("attendance_session")
    assert old_cookie is not None

    assert authenticated_client.post("/api/auth/logout").status_code == 204
    assert authenticated_client.get("/api/auth/me").status_code == 401
    authenticated_client.cookies.set("attendance_session", old_cookie)
    assert authenticated_client.get("/api/auth/me").status_code == 401


def test_scenario_13_rate_limit_is_scoped_by_username(
    client: TestClient, db: Session, admin: Admin, fake_password: str
) -> None:
    second_admin = Admin(username="second-fake-admin", password_hash=hash_password(fake_password))
    db.add(second_admin)
    db.commit()

    for _ in range(3):
        assert _login(client, admin.username, "fake-wrong-value").status_code == 401
    assert _login(client, admin.username, "fake-wrong-value").status_code == 429
    assert _login(client, second_admin.username, fake_password).status_code == 200


def test_scenario_14_cors_allows_only_configured_origin(client: TestClient) -> None:
    allowed = client.get("/api/employees", headers={"Origin": FRONTEND_ORIGIN})
    rejected = client.get("/api/employees", headers={"Origin": "http://untrusted.invalid"})

    assert allowed.headers["access-control-allow-origin"] == FRONTEND_ORIGIN
    assert "access-control-allow-origin" not in rejected.headers


def test_scenario_15_login_logs_do_not_contain_password(
    client: TestClient, admin: Admin, fake_password: str, caplog
) -> None:
    with caplog.at_level(logging.INFO):
        response = _login(client, admin.username, fake_password)

    assert response.status_code == 200
    assert fake_password not in caplog.text


def test_scenario_16_openapi_routes_and_employee_authentication(
    client: TestClient,
) -> None:

    expected_routes = {
        "/api/auth/login",
        "/api/auth/logout",
        "/api/auth/me",
        "/api/employees",
        "/api/employees/{employee_id}",
        "/api/employees/{employee_id}/withdraw-consent",
        "/api/kiosk/sessions",
        "/api/kiosk/sessions/{session_id}",
        "/api/kiosk/sessions/{session_id}/cancel",
        "/api/kiosk/sessions/{session_id}/frames",
        "/api/kiosk/sessions/{session_id}/finalize",
    }

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert set(schema["paths"]) == expected_routes

    expected_kiosk_methods = {
        "/api/kiosk/sessions": {"post"},
        "/api/kiosk/sessions/{session_id}": {"get"},
        "/api/kiosk/sessions/{session_id}/cancel": {"post"},
        "/api/kiosk/sessions/{session_id}/frames": {"post"},
        "/api/kiosk/sessions/{session_id}/finalize": {"post"},
    }

    for path, methods in expected_kiosk_methods.items():
        assert set(schema["paths"][path]) == methods

    requests = [
        ("GET", "/api/employees", None),
        (
            "POST",
            "/api/employees",
            {
                "name": "Fake",
                "consent_at": VALID_CONSENT,
            },
        ),
        ("GET", "/api/employees/1", None),
        ("PATCH", "/api/employees/1", {"active": False}),
        ("POST", "/api/employees/1/withdraw-consent", None),
        ("DELETE", "/api/employees/1", None),
    ]

    for method, path, payload in requests:
        response = client.request(
            method,
            path,
            json=payload,
        )

        assert response.status_code == 401, (
            f"Unauthenticated request was not rejected: "
            f"{method} {path}"
        )
def test_scenario_17_delete_with_events_returns_409(
    authenticated_client: TestClient, db: Session
) -> None:
    employee_id = _create_employee(authenticated_client)
    db.add(
        AttendanceEvent(
            employee_id=employee_id,
            type=AttendanceType.IN,
            score=0.9,
            flagged=False,
            note="fake retention event",
        )
    )
    db.commit()

    response = authenticated_client.delete(f"/api/employees/{employee_id}")
    db.expire_all()

    assert response.status_code == 409
    assert "attendance" in response.json()["detail"].lower()
    assert "deactivated" in response.json()["detail"].lower()
    assert db.get(Employee, employee_id) is not None
    assert (
        db.scalar(
            select(func.count())
            .select_from(AttendanceEvent)
            .where(AttendanceEvent.employee_id == employee_id)
        )
        == 1
    )


def test_scenario_18_delete_without_events_removes_embeddings(
    authenticated_client: TestClient, db: Session
) -> None:
    employee_id = _create_employee(authenticated_client)
    db.add(Embedding(employee_id=employee_id, vector=struct.pack("<128f", *([0.1] * 128))))
    db.commit()

    response = authenticated_client.delete(f"/api/employees/{employee_id}")
    db.expire_all()

    assert response.status_code == 204
    assert db.get(Employee, employee_id) is None
    assert (
        db.scalar(
            select(func.count()).select_from(Embedding).where(Embedding.employee_id == employee_id)
        )
        == 0
    )


def test_scenario_19_withdraw_consent_is_idempotent_and_keeps_events(
    authenticated_client: TestClient,
    client_factory: Callable[..., TestClient],
    db: Session,
) -> None:
    employee_id = _create_employee(authenticated_client)
    fake_vector = struct.pack("<128f", *([0.5] * 128))
    db.add(Embedding(employee_id=employee_id, vector=fake_vector))
    db.add(
        AttendanceEvent(
            employee_id=employee_id,
            type=AttendanceType.OUT,
            score=0.88,
            flagged=False,
            note="kept after withdrawal",
        )
    )
    db.commit()

    first = authenticated_client.post(f"/api/employees/{employee_id}/withdraw-consent")
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["active"] is False
    assert first_body["consent_withdrawn_at"] is not None
    withdrawn_at = first_body["consent_withdrawn_at"]

    db.expire_all()
    assert (
        db.scalar(
            select(func.count()).select_from(Embedding).where(Embedding.employee_id == employee_id)
        )
        == 0
    )
    assert (
        db.scalar(
            select(func.count())
            .select_from(AttendanceEvent)
            .where(AttendanceEvent.employee_id == employee_id)
        )
        == 1
    )

    second = authenticated_client.post(f"/api/employees/{employee_id}/withdraw-consent")
    assert second.status_code == 200
    assert second.json()["active"] is False
    assert second.json()["consent_withdrawn_at"] == withdrawn_at

    unauthenticated = client_factory().post(f"/api/employees/{employee_id}/withdraw-consent")
    assert unauthenticated.status_code == 401


def test_scenario_20_configured_session_lifetime_is_respected(
    client_factory: Callable[..., TestClient], admin: Admin, fake_password: str
) -> None:
    client = client_factory(session_minutes=45)
    response = _login(client, admin.username, fake_password)
    assert response.status_code == 200
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie
    assert "SameSite=lax" in cookie
    max_age = re.search(r"Max-Age=(\d+)", cookie)
    assert max_age is not None
    assert int(max_age.group(1)) == 45 * 60


def test_scenario_21_migration_upgrades_existing_employees_and_embeddings(
    tmp_path,
) -> None:

    import os

    from alembic import command
    from alembic.config import Config

    from backend.config import get_settings
    from backend.database import build_engine

    def migrate(database_url: str, revision: str) -> None:

        previous_url = os.environ.get(
            "ATTENDANCE_DATABASE_URL"
        )

        os.environ["ATTENDANCE_DATABASE_URL"] = database_url

        get_settings.cache_clear()

        try:
            command.upgrade(
                Config("backend/alembic.ini"),
                revision,
            )

        finally:
            if previous_url is None:
                os.environ.pop(
                    "ATTENDANCE_DATABASE_URL",
                    None,
                )
            else:
                os.environ[
                    "ATTENDANCE_DATABASE_URL"
                ] = previous_url

            get_settings.cache_clear()

    database_path = tmp_path / "upgrade.sqlite"

    database_url = (
        f"sqlite:///{database_path.as_posix()}"
    )

    migrate(database_url, "20261213_01")

    fake_vector = struct.pack(
        "<128f",
        *([0.33] * 128),
    )

    engine = build_engine(database_url)

    with engine.begin() as connection:

        employee_id = connection.execute(
            text(
                "INSERT INTO employees "
                "(name, active, consent_at, created_at) "
                "VALUES "
                "(:name, :active, :consent_at, :created_at)"
            ),
            {
                "name": "Pre-migration Employee",
                "active": True,
                "consent_at": "2026-12-13 00:00:00.000000",
                "created_at": "2026-12-13 00:00:00.000000",
            },
        ).lastrowid

        connection.execute(
            text(
                "INSERT INTO embeddings "
                "(employee_id, vector, created_at) "
                "VALUES "
                "(:employee_id, :vector, :created_at)"
            ),
            {
                "employee_id": employee_id,
                "vector": fake_vector,
                "created_at": "2026-12-13 00:00:00.000000",
            },
        )

        attendance_id = connection.execute(
            text(
                "INSERT INTO attendance_events "
                "(employee_id, type, timestamp, score, flagged) "
                "VALUES "
                "(:employee_id, :type, :timestamp, :score, :flagged)"
            ),
            {
                "employee_id": employee_id,
                "type": "in",
                "timestamp": "2026-12-13 08:00:00.000000",
                "score": 0.85,
                "flagged": False,
            },
        ).lastrowid

    engine.dispose()

    migrate(database_url, "head")

    engine = build_engine(database_url)

    try:
        with engine.connect() as connection:

            employee_columns = {
                row[1]
                for row in connection.execute(
                    text("PRAGMA table_info(employees)")
                )
            }

            assert "consent_withdrawn_at" in employee_columns

            attendance_columns = {
                row[1]
                for row in connection.execute(
                    text("PRAGMA table_info(attendance_events)")
                )
            }

            assert "recognition_session_id" in attendance_columns

            employee_count = connection.execute(
                text(
                    "SELECT COUNT(*) FROM employees "
                    "WHERE id = :id"
                ),
                {"id": employee_id},
            ).scalar()

            embedding_count = connection.execute(
                text(
                    "SELECT COUNT(*) FROM embeddings "
                    "WHERE employee_id = :id"
                ),
                {"id": employee_id},
            ).scalar()

            stored_vector = connection.execute(
                text(
                    "SELECT vector FROM embeddings "
                    "WHERE employee_id = :id"
                ),
                {"id": employee_id},
            ).scalar_one()

            withdrawn = connection.execute(
                text(
                    "SELECT consent_withdrawn_at "
                    "FROM employees WHERE id = :id"
                ),
                {"id": employee_id},
            ).scalar()

            attendance = connection.execute(
                text(
                    "SELECT employee_id, type, score, "
                    "flagged, recognition_session_id "
                    "FROM attendance_events "
                    "WHERE id = :id"
                ),
                {"id": attendance_id},
            ).mappings().one()

            version = connection.execute(
                text(
                    "SELECT version_num FROM alembic_version"
                )
            ).scalar()

            indexes = connection.execute(
                text("PRAGMA index_list(attendance_events)")
            ).all()

            unique_session_index = False

            for index in indexes:

                if not index[2]:
                    continue

                index_columns = connection.execute(
                    text(
                        "SELECT name FROM pragma_index_info(:name)"
                    ),
                    {"name": index[1]},
                ).scalars().all()

                if index_columns == ["recognition_session_id"]:
                    unique_session_index = True
                    break

            assert employee_count == 1
            assert embedding_count == 1
            assert stored_vector == fake_vector
            assert withdrawn is None

            assert attendance["employee_id"] == employee_id
            assert attendance["type"] == "in"
            assert attendance["score"] == 0.85
            assert not attendance["flagged"]
            assert attendance["recognition_session_id"] is None

            assert unique_session_index
            assert version == "20261216_04"

    finally:
        engine.dispose()
