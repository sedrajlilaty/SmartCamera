
import numpy as np
import pytest

from backend.models import Employee, Embedding, utc_now
from backend.recognition.cache import EmbeddingCache
from backend.recognition.embeddings import embedding_to_bytes


def make_vector(index: int):
    vector = np.zeros(128, dtype=np.float32)
    vector[index] = 1.0
    return vector


def add_employee(
    db,
    index=0,
    active=True,
    withdrawn=False,
):
    employee = Employee(
        name=f"Test Employee {index}",
        active=active,
        consent_at=utc_now(),
        consent_withdrawn_at=(
            utc_now() if withdrawn else None
        ),
    )

    db.add(employee)
    db.flush()

    db.add(
        Embedding(
            employee_id=employee.id,
            vector=embedding_to_bytes(
                make_vector(index)
            ),
        )
    )

    db.commit()

    return employee


def test_cache_is_initially_empty():
    cache = EmbeddingCache()

    assert cache.is_loaded is False


def test_cache_loads_lazily(db):
    employee = add_employee(db)
    cache = EmbeddingCache()

    assert cache.is_loaded is False

    result = cache.match_embedding(
        db,
        make_vector(0),
    )

    assert result == (employee.id, 1.0)
    assert cache.is_loaded is True


def test_empty_database(db):
    cache = EmbeddingCache()

    assert cache.size(db) == 0

    assert cache.match_embedding(
        db,
        make_vector(0),
    ) == (None, 0.0)


def test_inactive_employee_is_excluded(db):
    add_employee(db, active=False)

    cache = EmbeddingCache()

    assert cache.size(db) == 0


def test_withdrawn_consent_is_excluded(db):
    add_employee(
        db,
        active=True,
        withdrawn=True,
    )

    cache = EmbeddingCache()

    assert cache.size(db) == 0


def test_only_eligible_employees_are_loaded(db):
    employee = add_employee(db, index=0)

    add_employee(
        db,
        index=1,
        active=False,
    )

    add_employee(
        db,
        index=2,
        withdrawn=True,
    )

    cache = EmbeddingCache()

    assert cache.size(db) == 1

    assert cache.match_embedding(
        db,
        make_vector(0),
    ) == (employee.id, 1.0)


def test_cache_reuses_matcher(db, monkeypatch):
    add_employee(db)

    cache = EmbeddingCache()
    original_loader = cache._load_matcher
    calls = 0

    def counted_loader(session):
        nonlocal calls
        calls += 1
        return original_loader(session)

    monkeypatch.setattr(
        cache,
        "_load_matcher",
        counted_loader,
    )

    for _ in range(5):
        cache.match_embedding(
            db,
            make_vector(0),
        )

    assert calls == 1


def test_manual_invalidation(db):
    add_employee(db)

    cache = EmbeddingCache()

    assert cache.size(db) == 1

    cache.invalidate()

    assert cache.is_loaded is False
    assert cache.size(db) == 1


def test_mutation_invalidates_cache(db):
    employee = add_employee(db)

    cache = EmbeddingCache()

    assert cache.size(db) == 1

    with cache.mutation(db):
        employee.active = False

    assert cache.is_loaded is False
    assert cache.size(db) == 0


def test_failed_mutation_preserves_cache(db):
    employee = add_employee(db)

    cache = EmbeddingCache()

    assert cache.size(db) == 1

    with pytest.raises(RuntimeError):
        with cache.mutation(db):
            employee.active = False
            db.flush()

            raise RuntimeError("Simulated failure")

    db.refresh(employee)

    assert employee.active is True
    assert cache.is_loaded is True
    assert cache.size(db) == 1


def test_new_embedding_invalidates_cache(db):
    employee = add_employee(db)

    cache = EmbeddingCache()

    assert cache.size(db) == 1

    with cache.mutation(db):
        db.add(
            Embedding(
                employee_id=employee.id,
                vector=embedding_to_bytes(
                    make_vector(1)
                ),
            )
        )

    assert cache.size(db) == 2

    assert cache.match_embedding(
        db,
        make_vector(1),
    ) == (employee.id, 1.0)


def test_embedding_deletion_invalidates_cache(db):
    employee = add_employee(db)

    cache = EmbeddingCache()

    assert cache.size(db) == 1

    with cache.mutation(db):
        db.delete(employee.embeddings[0])

    assert cache.size(db) == 0


def test_custom_threshold(db):
    add_employee(db)

    cache = EmbeddingCache(threshold=0.8)

    query = make_vector(0) + make_vector(1)

    employee_id, score = cache.match_embedding(
        db,
        query,
    )

    assert employee_id is None
    assert score == pytest.approx(
        1 / np.sqrt(2)
    )


def test_api_deactivation_invalidates_cache(
    db,
    authenticated_client,
):
    employee = add_employee(db)

    cache = (
        authenticated_client.app.state.embedding_cache
    )

    assert cache.size(db) == 1

    response = authenticated_client.patch(
        f"/api/employees/{employee.id}",
        json={"active": False},
    )

    assert response.status_code == 200
    assert cache.is_loaded is False

    db.rollback()

    assert cache.size(db) == 0


def test_api_reactivation_invalidates_cache(
    db,
    authenticated_client,
):
    employee = add_employee(db, active=False)

    cache = (
        authenticated_client.app.state.embedding_cache
    )

    assert cache.size(db) == 0

    response = authenticated_client.patch(
        f"/api/employees/{employee.id}",
        json={"active": True},
    )

    assert response.status_code == 200
    assert cache.is_loaded is False

    db.rollback()

    assert cache.size(db) == 1


def test_api_withdrawal_invalidates_cache(
    db,
    authenticated_client,
):
    employee = add_employee(db)

    cache = (
        authenticated_client.app.state.embedding_cache
    )

    assert cache.size(db) == 1

    response = authenticated_client.post(
        f"/api/employees/{employee.id}/withdraw-consent"
    )

    assert response.status_code == 200
    assert cache.is_loaded is False

    db.rollback()

    assert cache.size(db) == 0

    assert cache.match_embedding(
        db,
        make_vector(0),
    ) == (None, 0.0)


def test_api_deletion_invalidates_cache(
    db,
    authenticated_client,
):
    employee = add_employee(db)

    cache = (
        authenticated_client.app.state.embedding_cache
    )

    assert cache.size(db) == 1

    response = authenticated_client.delete(
        f"/api/employees/{employee.id}"
    )

    assert response.status_code == 204
    assert cache.is_loaded is False

    db.rollback()

    assert cache.size(db) == 0


def test_application_cache_isolation(client_factory):
    first_client = client_factory()
    second_client = client_factory()

    assert (
        first_client.app.state.embedding_cache
        is not second_client.app.state.embedding_cache
    )
