import os
from collections.abc import Generator
from pathlib import Path

os.environ.setdefault("ATTENDANCE_SECRET_KEY", "test-secret-key-that-is-at-least-32-characters")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.config import Settings
from backend.database import Base, build_engine, get_db
from backend.main import create_app
from backend.models import Admin
from backend.security import hash_password


@pytest.fixture
def db(tmp_path: Path) -> Generator[Session, None, None]:
    engine = build_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with factory() as session:
        yield session
    engine.dispose()


@pytest.fixture
def client(db: Session) -> Generator[TestClient, None, None]:
    settings = Settings(
        secret_key="test-secret-key-that-is-at-least-32-characters",
        database_url="sqlite://",
        frontend_origin="http://test-frontend.local",
        login_rate_limit=5,
    )
    app = create_app(settings)

    def override_db() -> Generator[Session, None, None]:
        yield db

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def admin(db: Session) -> Admin:
    admin = Admin(username="admin", password_hash=hash_password("correct horse battery staple"))
    db.add(admin)
    db.commit()
    db.refresh(admin)
    return admin


@pytest.fixture
def authenticated_client(client: TestClient, admin: Admin) -> TestClient:
    response = client.post(
        "/api/auth/login",
        json={"username": admin.username, "password": "correct horse battery staple"},
    )
    assert response.status_code == 200
    return client
