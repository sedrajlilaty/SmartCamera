import os
from collections.abc import Callable, Generator
from pathlib import Path

# Set every backend setting before importing backend modules. Disabling the
# Settings dotenv source below guarantees tests never inspect a real .env file.
os.environ["ATTENDANCE_SECRET_KEY"] = "throwaway-test-secret-value-with-32-characters"
os.environ["ATTENDANCE_DATABASE_URL"] = "sqlite://"
os.environ["ATTENDANCE_FRONTEND_ORIGIN"] = "http://test-frontend.local"
os.environ["ATTENDANCE_SESSION_MAX_AGE_SECONDS"] = "300"
os.environ["ATTENDANCE_LOGIN_RATE_LIMIT"] = "3"
os.environ["ATTENDANCE_LOGIN_RATE_WINDOW_SECONDS"] = "60"
os.environ["ATTENDANCE_COOKIE_SECURE"] = "false"
os.environ["ATTENDANCE_TEST_PASSWORD"] = "fake-test-password-value"

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.config import Settings, get_settings

Settings.model_config["env_file"] = None

from backend.database import build_engine, get_db
from backend.main import create_app
from backend.models import Admin
from backend.security import hash_password


class DatabaseHarness:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _migrate_database(database_url: str) -> None:
    previous_url = os.environ["ATTENDANCE_DATABASE_URL"]
    os.environ["ATTENDANCE_DATABASE_URL"] = database_url
    get_settings.cache_clear()
    try:
        alembic_config = Config("backend/alembic.ini")
        command.upgrade(alembic_config, "head")
    finally:
        os.environ["ATTENDANCE_DATABASE_URL"] = previous_url
        get_settings.cache_clear()


def _build_test_app(harness: DatabaseHarness, *, cookie_secure: bool = False) -> FastAPI:
    settings = Settings(
        _env_file=None,
        secret_key=os.environ["ATTENDANCE_SECRET_KEY"],
        database_url=str(harness.engine.url),
        frontend_origin=os.environ["ATTENDANCE_FRONTEND_ORIGIN"],
        session_max_age_seconds=300,
        login_rate_limit=3,
        login_rate_window_seconds=60,
        cookie_secure=cookie_secure,
    )
    app = create_app(settings)

    def override_db() -> Generator[Session, None, None]:
        with harness.sessions() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    return app


@pytest.fixture
def database_harness(tmp_path: Path) -> Generator[DatabaseHarness, None, None]:
    database_path = tmp_path / "scenario.sqlite"
    database_url = f"sqlite:///{database_path.as_posix()}"
    _migrate_database(database_url)
    engine = build_engine(database_url)
    harness = DatabaseHarness(engine)
    yield harness
    engine.dispose()


@pytest.fixture
def db(database_harness: DatabaseHarness) -> Generator[Session, None, None]:
    with database_harness.sessions() as session:
        yield session


@pytest.fixture
def client_factory(
    database_harness: DatabaseHarness,
) -> Generator[Callable[..., TestClient], None, None]:
    clients: list[TestClient] = []

    def make_client(*, cookie_secure: bool = False, raise_server_exceptions: bool = True) -> TestClient:
        app = _build_test_app(database_harness, cookie_secure=cookie_secure)
        test_client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
        test_client.__enter__()
        clients.append(test_client)
        return test_client

    yield make_client
    for test_client in reversed(clients):
        test_client.__exit__(None, None, None)


@pytest.fixture
def client(client_factory: Callable[..., TestClient]) -> TestClient:
    return client_factory()


@pytest.fixture
def fake_password() -> str:
    return os.environ["ATTENDANCE_TEST_PASSWORD"]


@pytest.fixture
def admin(db: Session, fake_password: str) -> Admin:
    admin = Admin(username="scenario-admin", password_hash=hash_password(fake_password))
    db.add(admin)
    db.commit()
    db.refresh(admin)
    return admin


@pytest.fixture
def authenticated_client(client: TestClient, admin: Admin, fake_password: str) -> TestClient:
    response = client.post(
        "/api/auth/login",
        json={"username": admin.username, "password": fake_password},
    )
    assert response.status_code == 200
    return client
