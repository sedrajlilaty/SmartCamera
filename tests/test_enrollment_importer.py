
from datetime import datetime, timezone

import numpy as np
import pytest
from sqlalchemy import func, select

from backend.cli.import_enrolled import build_parser
from backend.models import Employee, Embedding, utc_now
from backend.recognition.embeddings import embedding_to_bytes
from backend.recognition.importer import (
    EnrollmentImportError,
    import_enrolled,
    load_enrollment_file,
    normalize_name,
)


CONSENT_AT = datetime(
    2026, 1, 1,
    tzinfo=timezone.utc,
)


def make_vector(index: int = 0):
    vector = np.zeros(128, dtype=np.float32)
    vector[index] = 1.0
    return vector


def save_samples(directory, name, indices=(0, 1)):
    path = directory / f"{name}.npy"

    samples = np.stack([
        make_vector(index)
        for index in indices
    ])

    np.save(path, samples)

    return path


def count_employees(db):
    return db.scalar(
        select(func.count()).select_from(Employee)
    )


def count_embeddings(db):
    return db.scalar(
        select(func.count()).select_from(Embedding)
    )


@pytest.fixture
def enrollment_dir(tmp_path):
    directory = tmp_path / "synthetic_enrollment"
    directory.mkdir()
    return directory


def test_normalize_name():
    assert normalize_name(" Employee A ") == "employee a"


@pytest.mark.parametrize(
    "name",
    ["", "   ", "a" * 201, "موظف", "a\nb"],
)
def test_invalid_name(name):
    with pytest.raises(EnrollmentImportError):
        normalize_name(name)


def test_load_valid_file(enrollment_dir):
    path = save_samples(
        enrollment_dir,
        "employee_a",
    )

    vectors = load_enrollment_file(path)

    assert len(vectors) == 2
    assert all(len(vector) == 512 for vector in vectors)


def test_import_new_employee(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a")

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.files_processed == 1
    assert report.employees_created == 1
    assert report.embeddings_added == 2

    assert count_employees(db) == 1
    assert count_embeddings(db) == 2

    employee = db.scalar(select(Employee))

    assert employee.name == "employee_a"
    assert employee.active is True


def test_import_multiple_employees(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a", (0, 1))
    save_samples(enrollment_dir, "employee_b", (2, 3))

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.employees_created == 2
    assert report.embeddings_added == 4

    assert count_employees(db) == 2
    assert count_embeddings(db) == 4


def test_repeated_import_is_idempotent(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a")

    import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.employees_created == 0
    assert report.employees_reused == 1
    assert report.embeddings_added == 0
    assert report.embeddings_skipped == 2

    assert count_employees(db) == 1
    assert count_embeddings(db) == 2


def test_duplicate_samples_in_same_file(db, enrollment_dir):
    save_samples(
        enrollment_dir,
        "employee_a",
        (0, 0, 1, 1),
    )

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.embeddings_added == 2
    assert report.embeddings_skipped == 2
    assert count_embeddings(db) == 2


def test_import_adds_only_new_samples(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a", (0, 1))

    import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    save_samples(enrollment_dir, "employee_a", (0, 1, 2))

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.embeddings_added == 1
    assert report.embeddings_skipped == 2
    assert count_embeddings(db) == 3


def test_existing_employee_reused(db, enrollment_dir):
    employee = Employee(
        name="Employee_A",
        active=True,
        consent_at=CONSENT_AT,
    )

    db.add(employee)
    db.commit()

    save_samples(enrollment_dir, "employee_a")

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.employees_created == 0
    assert report.employees_reused == 1
    assert count_employees(db) == 1

    embeddings = db.scalars(select(Embedding)).all()

    assert all(
        embedding.employee_id == employee.id
        for embedding in embeddings
    )


def test_dry_run_does_not_save(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a")

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
        dry_run=True,
    )

    assert report.dry_run is True
    assert report.employees_created == 1
    assert report.embeddings_added == 2

    assert count_employees(db) == 0
    assert count_embeddings(db) == 0


def test_dry_run_preserves_existing_data(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a", (0,))

    import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    save_samples(enrollment_dir, "employee_a", (0, 1))

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
        dry_run=True,
    )

    assert report.embeddings_added == 1
    assert count_employees(db) == 1
    assert count_embeddings(db) == 1


def test_inactive_employee_skipped(db, enrollment_dir):
    db.add(
        Employee(
            name="employee_a",
            active=False,
            consent_at=CONSENT_AT,
        )
    )

    db.commit()

    save_samples(enrollment_dir, "employee_a")

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.employees_skipped == 1
    assert report.embeddings_added == 0
    assert count_embeddings(db) == 0


def test_withdrawn_consent_skipped(db, enrollment_dir):
    db.add(
        Employee(
            name="employee_a",
            active=True,
            consent_at=CONSENT_AT,
            consent_withdrawn_at=utc_now(),
        )
    )

    db.commit()

    save_samples(enrollment_dir, "employee_a")

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.employees_skipped == 1
    assert count_embeddings(db) == 0


def test_naive_consent_rejected(db, enrollment_dir):
    save_samples(enrollment_dir, "employee_a")

    with pytest.raises(EnrollmentImportError):
        import_enrolled(
            db,
            enrollment_dir,
            datetime(2026, 1, 1),
        )

    assert count_employees(db) == 0


@pytest.mark.parametrize(
    "shape",
    [(128,), (2, 127), (2, 129), (0, 128), (2, 1, 128)],
)
def test_invalid_sample_shape(enrollment_dir, shape):
    path = enrollment_dir / "invalid.npy"

    np.save(
        path,
        np.ones(shape, dtype=np.float32),
    )

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


@pytest.mark.parametrize(
    "value",
    [0.0, np.nan, np.inf, -np.inf],
)
def test_invalid_embedding_values(enrollment_dir, value):
    path = enrollment_dir / "invalid.npy"

    np.save(
        path,
        np.full((1, 128), value, dtype=np.float32),
    )

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


def test_integer_embeddings_rejected(enrollment_dir):
    path = enrollment_dir / "invalid.npy"

    np.save(
        path,
        np.ones((1, 128), dtype=np.int32),
    )

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


def test_pickle_objects_rejected(enrollment_dir):
    path = enrollment_dir / "invalid.npy"

    np.save(
        path,
        np.array([{"synthetic": True}], dtype=object),
    )

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


def test_corrupted_file_rejected(enrollment_dir):
    path = enrollment_dir / "invalid.npy"

    path.write_bytes(b"not a numpy file")

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


def test_missing_directory(db, tmp_path):
    with pytest.raises(EnrollmentImportError):
        import_enrolled(
            db,
            tmp_path / "missing",
            CONSENT_AT,
        )


def test_empty_directory(db, enrollment_dir):
    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.files_processed == 0
    assert count_employees(db) == 0


def test_non_npy_files_ignored(db, enrollment_dir):
    (enrollment_dir / "readme.txt").write_text(
        "Synthetic test data",
        encoding="utf-8",
    )

    report = import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    assert report.files_processed == 0


def test_import_is_atomic(db, enrollment_dir):
    save_samples(enrollment_dir, "a_valid")

    invalid = enrollment_dir / "z_invalid.npy"
    invalid.write_bytes(b"invalid file")

    with pytest.raises(EnrollmentImportError):
        import_enrolled(
            db,
            enrollment_dir,
            CONSENT_AT,
        )

    assert count_employees(db) == 0
    assert count_embeddings(db) == 0


def test_ambiguous_employee_name(db, enrollment_dir):
    for _ in range(2):
        db.add(
            Employee(
                name="employee_a",
                active=True,
                consent_at=CONSENT_AT,
            )
        )

    db.commit()

    save_samples(enrollment_dir, "employee_a")

    with pytest.raises(
        EnrollmentImportError,
        match="Ambiguous",
    ):
        import_enrolled(
            db,
            enrollment_dir,
            CONSENT_AT,
        )

    assert count_employees(db) == 2
    assert count_embeddings(db) == 0


def test_serialized_embedding_matches_original(
    db,
    enrollment_dir,
):
    save_samples(enrollment_dir, "employee_a", (0,))

    import_enrolled(
        db,
        enrollment_dir,
        CONSENT_AT,
    )

    embedding = db.scalar(select(Embedding))

    assert embedding.vector == embedding_to_bytes(
        make_vector(0)
    )


def test_sample_count_limit(enrollment_dir):
    path = enrollment_dir / "invalid.npy"

    np.save(
        path,
        np.ones((1001, 128), dtype=np.float32),
    )

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


def test_file_size_limit(enrollment_dir, monkeypatch):
    path = save_samples(enrollment_dir, "employee_a")

    monkeypatch.setattr(
        "backend.recognition.importer.MAX_FILE_BYTES",
        10,
    )

    with pytest.raises(EnrollmentImportError):
        load_enrollment_file(path)


def test_cli_valid_arguments():
    args = build_parser().parse_args([
        "--dir", "synthetic",
        "--consent-at", "2026-01-01T10:00:00+00:00",
        "--dry-run",
    ])

    assert args.dry_run is True
    assert args.consent_at.tzinfo is not None


def test_cli_requires_consent():
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "--dir", "synthetic",
        ])


def test_cli_rejects_naive_consent():
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "--dir", "synthetic",
            "--consent-at", "2026-01-01T10:00:00",
        ])
