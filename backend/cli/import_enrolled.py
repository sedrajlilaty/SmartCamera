
import argparse
from datetime import datetime
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from backend.database import SessionLocal
from backend.recognition.importer import (
    EnrollmentImportError,
    import_enrolled,
    validate_consent,
)


def parse_consent_date(value: str) -> datetime:
    """Parse an ISO-8601 timezone-aware consent date."""

    try:
        consent_at = datetime.fromisoformat(value)
        validate_consent(consent_at)

    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Consent date must be ISO-8601 "
            "and include a timezone"
        ) from exc

    return consent_at


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import legacy face enrollment data."
    )

    parser.add_argument(
        "--dir",
        type=Path,
        required=True,
        help="Directory containing legacy NPY files",
    )

    parser.add_argument(
        "--consent-at",
        type=parse_consent_date,
        required=True,
        help="Verified consent date in ISO-8601 format",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate import without saving changes",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        with SessionLocal() as db:
            report = import_enrolled(
                db=db,
                directory=args.dir,
                consent_at=args.consent_at,
                dry_run=args.dry_run,
            )

    except EnrollmentImportError as exc:
        raise SystemExit(
            f"Import failed: {exc}"
        ) from None

    except (SQLAlchemyError, OSError):
        raise SystemExit(
            "Import failed due to a database or filesystem error."
        ) from None

    print(
        "Dry run completed."
        if report.dry_run
        else "Import completed."
    )

    print(f"Files processed: {report.files_processed}")
    print(f"Employees created: {report.employees_created}")
    print(f"Employees reused: {report.employees_reused}")
    print(f"Employees skipped: {report.employees_skipped}")
    print(f"Embeddings added: {report.embeddings_added}")
    print(f"Embeddings skipped: {report.embeddings_skipped}")

    if report.dry_run:
        print("No changes were saved to the database.")


if __name__ == "__main__":
    main()
