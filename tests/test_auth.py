from fastapi.testclient import TestClient

from backend.models import Admin
from backend.security import hash_password, verify_password


def test_password_hashing() -> None:
    password_hash = hash_password("a private password")

    assert password_hash != "a private password"
    assert verify_password("a private password", password_hash)
    assert not verify_password("wrong password", password_hash)


def test_login_sets_httponly_session_cookie(
    client: TestClient, admin: Admin, fake_password: str
) -> None:
    response = client.post(
        "/api/auth/login",
        json={"username": admin.username, "password": fake_password},
    )

    assert response.status_code == 200
    cookie = response.headers["set-cookie"].lower()
    assert "attendance_session=" in cookie
    assert "httponly" in cookie
    assert client.get("/api/auth/me").status_code == 200


def test_login_rejects_wrong_password(client: TestClient, admin: Admin) -> None:
    response = client.post("/api/auth/login", json={"username": admin.username, "password": "wrong"})

    assert response.status_code == 401


def test_login_is_rate_limited(client: TestClient, admin: Admin) -> None:
    for _ in range(3):
        response = client.post("/api/auth/login", json={"username": admin.username, "password": "wrong"})
        assert response.status_code == 401

    response = client.post("/api/auth/login", json={"username": admin.username, "password": "wrong"})
    assert response.status_code == 429
