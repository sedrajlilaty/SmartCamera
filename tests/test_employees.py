from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.models import Embedding, Employee


@pytest.mark.parametrize(
    ("method", "path", "json"),
    [
        ("get", "/api/employees", None),
        ("post", "/api/employees", {"name": "Test", "consent_at": "2026-01-01T00:00:00Z"}),
        ("get", "/api/employees/1", None),
        ("patch", "/api/employees/1", {"active": False}),
        ("post", "/api/employees/1/withdraw-consent", None),
        ("delete", "/api/employees/1", None),
    ],
)
def test_every_employee_endpoint_requires_authentication(
    client: TestClient, method: str, path: str, json: dict[str, object] | None
) -> None:
    response = client.request(method, path, json=json)

    assert response.status_code == 401


def test_create_employee_requires_consent(authenticated_client: TestClient) -> None:
    response = authenticated_client.post("/api/employees", json={"name": "No consent"})

    assert response.status_code == 422


def test_employee_crud(authenticated_client: TestClient) -> None:
    created = authenticated_client.post(
        "/api/employees",
        json={"name": "Ada Lovelace", "consent_at": "2026-12-13T10:00:00Z"},
    )
    assert created.status_code == 201
    employee_id = created.json()["id"]

    assert authenticated_client.get("/api/employees").json()[0]["name"] == "Ada Lovelace"
    updated = authenticated_client.patch(f"/api/employees/{employee_id}", json={"active": False})
    assert updated.status_code == 200
    assert updated.json()["active"] is False
    assert authenticated_client.get(f"/api/employees/{employee_id}").status_code == 200
    assert authenticated_client.delete(f"/api/employees/{employee_id}").status_code == 204
    assert authenticated_client.get(f"/api/employees/{employee_id}").status_code == 404


def test_database_cascade_deletes_embeddings(db: Session) -> None:
    employee = Employee(
        name="Consenting employee",
        consent_at=datetime(2026, 12, 13, tzinfo=timezone.utc),
    )
    db.add(employee)
    db.commit()
    db.add(Embedding(employee_id=employee.id, vector=bytes(128 * 4)))
    db.commit()

    db.execute(delete(Employee).where(Employee.id == employee.id))
    db.commit()

    assert db.scalar(select(func.count()).select_from(Embedding)) == 0
