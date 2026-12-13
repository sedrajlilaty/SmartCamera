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
    assert 0 < int(max_age.group(1)) <= 3600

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


def test_scenario_16_openapi_routes_and_employee_authentication(client: TestClient) -> None:
    expected_routes = {
        "/api/auth/login",
        "/api/auth/logout",
        "/api/auth/me",
        "/api/employees",
        "/api/employees/{employee_id}",
    }
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == expected_routes

    requests = [
        ("GET", "/api/employees", None),
        ("POST", "/api/employees", {"name": "Fake", "consent_at": VALID_CONSENT}),
        ("GET", "/api/employees/1", None),
        ("PATCH", "/api/employees/1", {"active": False}),
        ("DELETE", "/api/employees/1", None),
    ]
    for method, path, payload in requests:
        assert client.request(method, path, json=payload).status_code == 401


def test_current_attendance_event_delete_behavior(
    client_factory: Callable[..., TestClient], db: Session, admin: Admin, fake_password: str
) -> None:
    employee = Employee(
        name="Fake Employee With Event",
        consent_at=datetime(2026, 12, 13, tzinfo=timezone.utc),
    )
    db.add(employee)
    db.commit()
    db.add(
        AttendanceEvent(
            employee_id=employee.id,
            type=AttendanceType.IN,
            score=0.9,
            flagged=False,
            note="fake verification event",
        )
    )
    db.commit()
    employee_id = employee.id

    client = client_factory(raise_server_exceptions=False)
    assert _login(client, admin.username, fake_password).status_code == 200
    response = client.delete(f"/api/employees/{employee_id}")
    db.expire_all()

    assert response.status_code == 500
    assert db.get(Employee, employee_id) is not None
    assert db.scalar(
        select(func.count()).select_from(AttendanceEvent).where(AttendanceEvent.employee_id == employee_id)
    ) == 1
