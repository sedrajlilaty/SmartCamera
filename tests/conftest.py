import atexit
import os
import shutil
import uuid
from collections.abc import Callable, Generator
from pathlib import Path

os.environ.pop("ATTENDANCE_KIOSK_KEY", None)
os.environ["ATTENDANCE_KIOSK_RATE_LIMIT"] = "60"
os.environ["ATTENDANCE_KIOSK_RATE_WINDOW_SECONDS"] = "10"
os.environ["ATTENDANCE_MATCH_THRESHOLD"] = "0.6"
os.environ["ATTENDANCE_MAX_FRAME_BYTES"] = "2097152"
os.environ["ATTENDANCE_MAX_FRAME_PIXELS"] = "2073600"
# Set every backend setting before importing backend modules. Disabling the
# Settings dotenv source below guarantees tests never inspect a real .env file.
os.environ["ATTENDANCE_SECRET_KEY"] = "throwaway-test-secret-value-with-32-characters"
os.environ["ATTENDANCE_DATABASE_URL"] = "sqlite://"
os.environ["ATTENDANCE_FRONTEND_ORIGIN"] = "http://test-frontend.local"
os.environ["ATTENDANCE_SESSION_MINUTES"] = "5"
os.environ["ATTENDANCE_LOGIN_RATE_LIMIT"] = "3"
os.environ["ATTENDANCE_LOGIN_RATE_WINDOW_SECONDS"] = "60"
os.environ["ATTENDANCE_COOKIE_SECURE"] = "false"
os.environ["ATTENDANCE_TEST_PASSWORD"] = "fake-test-password-value"

os.environ["ATTENDANCE_RECOGNITION_SESSION_SECONDS"] = "10"
os.environ["ATTENDANCE_RECOGNITION_FRAMES_PER_SECOND"] = "5"
os.environ["ATTENDANCE_RECOGNITION_CONFIRMATION_SECONDS"] = "5"
os.environ["ATTENDANCE_RECOGNITION_RETENTION_SECONDS"] = "60"
os.environ["ATTENDANCE_RECOGNITION_MAX_SESSIONS"] = "128"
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


_TEMP_ROOT = Path(".pytest_tmp_local")
_ACTIVE_BASETEMP: Path | None = None


def _safe_remove_path(path: Path) -> None:
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def pytest_configure(config: pytest.Config) -> None:
    """Use a unique basetemp per run so a locked previous folder cannot block tests."""
    global _ACTIVE_BASETEMP
    run_name = f"run-{uuid.uuid4().hex}"
    candidates = [
        _TEMP_ROOT / run_name,
        Path(os.environ.get("TEMP", os.environ.get("TMP", "."))) / f"attendance-pytest-{uuid.uuid4().hex}",
    ]
    for candidate in candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.mkdir(parents=True, exist_ok=True)
            # Prove the folder is usable before handing it to pytest.
            probe = candidate / ".writable"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            _ACTIVE_BASETEMP = candidate
            config.option.basetemp = candidate
            atexit.register(_safe_remove_path, candidate)
            return
        except OSError:
            _safe_remove_path(candidate)
            continue
    raise RuntimeError("Could not create a writable pytest temporary directory")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _ACTIVE_BASETEMP is not None:
        _safe_remove_path(_ACTIVE_BASETEMP)


class DatabaseHarness:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _migrate_database(database_url: str, *, revision: str = "head") -> None:
    previous_url = os.environ["ATTENDANCE_DATABASE_URL"]
    os.environ["ATTENDANCE_DATABASE_URL"] = database_url
    get_settings.cache_clear()
    try:
        alembic_config = Config("backend/alembic.ini")
        command.upgrade(alembic_config, revision)
    finally:
        os.environ["ATTENDANCE_DATABASE_URL"] = previous_url
        get_settings.cache_clear()


def _build_test_app(
    harness: DatabaseHarness,
    *,
    cookie_secure: bool = False,
    session_minutes: int = 5,
) -> FastAPI:
    settings = Settings(
        _env_file=None,
        secret_key=os.environ["ATTENDANCE_SECRET_KEY"],
        database_url=str(harness.engine.url),
        frontend_origin=os.environ["ATTENDANCE_FRONTEND_ORIGIN"],
        session_minutes=session_minutes,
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

    def make_client(
        *,
        cookie_secure: bool = False,
        raise_server_exceptions: bool = True,
        session_minutes: int = 5,
    ) -> TestClient:
        app = _build_test_app(
            database_harness,
            cookie_secure=cookie_secure,
            session_minutes=session_minutes,
        )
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
