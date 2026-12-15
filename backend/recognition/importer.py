
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import Employee, Embedding
from backend.recognition.embeddings import (
    EMBEDDING_DIM,
    embedding_to_bytes,
)


MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_SAMPLES_PER_FILE = 1000


class EnrollmentImportError(ValueError):
    """Raised when enrollment data cannot be imported safely."""


@dataclass(slots=True)
class ImportReport:
    files_processed: int = 0
    employees_created: int = 0
    employees_reused: int = 0
    employees_skipped: int = 0
    embeddings_added: int = 0
    embeddings_skipped: int = 0
    dry_run: bool = False


def normalize_name(name: str) -> str:
    """Normalize legacy employee names."""

    normalized = name.strip().casefold()

    if not normalized:
        raise EnrollmentImportError(
            "Employee name cannot be empty"
        )

    if len(normalized) > 200:
        raise EnrollmentImportError(
            "Employee name exceeds maximum length"
        )

    if not normalized.isascii():
        raise EnrollmentImportError(
            "Legacy employee names must be ASCII"
        )

    if not normalized.isprintable():
        raise EnrollmentImportError(
            "Employee name contains invalid characters"
        )

    return normalized


def validate_consent(consent_at: datetime) -> None:
    """Require an explicit timezone-aware consent date."""

    if not isinstance(consent_at, datetime):
        raise EnrollmentImportError(
            "Consent date must be a datetime"
        )

    if (
        consent_at.tzinfo is None
        or consent_at.utcoffset() is None
    ):
        raise EnrollmentImportError(
            "Consent date must include a timezone"
        )


def load_enrollment_file(path: Path) -> list[bytes]:
    """Load and validate legacy embeddings."""

    if path.suffix.lower() != ".npy":
        raise EnrollmentImportError(
            "Only NPY enrollment files are supported"
        )

    if path.is_symlink() or not path.is_file():
        raise EnrollmentImportError(
            "Invalid enrollment file"
        )

    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise EnrollmentImportError(
                "Enrollment file exceeds size limit"
            )

        samples = np.load(
            path,
            allow_pickle=False,
        )

    except EnrollmentImportError:
        raise

    except (ValueError, OSError, EOFError) as exc:
        raise EnrollmentImportError(
            "Unable to load enrollment file"
        ) from exc

    if not isinstance(samples, np.ndarray):
        if hasattr(samples, "close"):
            samples.close()

        raise EnrollmentImportError(
            "Enrollment file must contain an array"
        )

    if (
        samples.ndim != 2
        or samples.shape[1] != EMBEDDING_DIM
    ):
        raise EnrollmentImportError(
            "Expected enrollment shape (N, 128)"
        )

    if not 1 <= samples.shape[0] <= MAX_SAMPLES_PER_FILE:
        raise EnrollmentImportError(
            "Invalid number of enrollment samples"
        )

    try:
        return [
            embedding_to_bytes(sample)
            for sample in samples
        ]

    except (TypeError, ValueError) as exc:
        raise EnrollmentImportError(
            "Enrollment contains invalid embeddings"
        ) from exc


def find_employee(
    db: Session,
    name: str,
) -> Employee | None:
    """Find an employee without ambiguous name matching."""

    employees = db.scalars(
        select(Employee)
    ).all()

    matches = [
        employee
        for employee in employees
        if employee.name.strip().casefold() == name
    ]

    if len(matches) > 1:
        raise EnrollmentImportError(
            "Ambiguous employee identity"
        )

    return matches[0] if matches else None


def import_enrolled(
    db: Session,
    directory: Path,
    consent_at: datetime,
    *,
    dry_run: bool = False,
) -> ImportReport:
    """Import legacy enrollment files in one transaction."""

    validate_consent(consent_at)

    directory = Path(directory)

    if not directory.is_dir():
        raise EnrollmentImportError(
            "Enrollment directory does not exist"
        )

    report = ImportReport(dry_run=dry_run)

    try:
        files = sorted(
            path
            for path in directory.iterdir()
            if path.suffix.lower() == ".npy"
        )

        processed_names: set[str] = set()

        for path in files:
            name = normalize_name(path.stem)

            if name in processed_names:
                raise EnrollmentImportError(
                    "Multiple files resolve to the same name"
                )

            processed_names.add(name)

            report.files_processed += 1

            employee = find_employee(db, name)

            if employee is not None:
                if (
                    not employee.active
                    or employee.consent_withdrawn_at is not None
                ):
                    report.employees_skipped += 1
                    continue

            vectors = load_enrollment_file(path)

            if employee is None:
                employee = Employee(
                    name=name,
                    active=True,
                    consent_at=consent_at,
                )

                db.add(employee)
                db.flush()

                report.employees_created += 1

            else:
                report.employees_reused += 1

            existing_vectors = set(
                db.scalars(
                    select(Embedding.vector).where(
                        Embedding.employee_id == employee.id
                    )
                ).all()
            )

            for vector in vectors:
                if vector in existing_vectors:
                    report.embeddings_skipped += 1
                    continue

                db.add(
                    Embedding(
                        employee_id=employee.id,
                        vector=vector,
                    )
                )

                existing_vectors.add(vector)
                report.embeddings_added += 1

            db.flush()

        if dry_run:
            db.rollback()
        else:
            db.commit()

    except BaseException:
        db.rollback()
        raise

    return report
