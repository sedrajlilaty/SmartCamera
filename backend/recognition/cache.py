
from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock

from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import MATCH_THRESHOLD
from backend.models import Employee, Embedding
from backend.recognition.embeddings import bytes_to_embedding
from backend.recognition.matcher import EmbeddingMatcher


class EmbeddingCache:
    """Thread-safe cache of eligible employee embeddings."""

    def __init__(
        self,
        threshold: float = MATCH_THRESHOLD,
        margin: float = 0.05,
    ) -> None:

        self._threshold = threshold
        self._margin = margin

        self._matcher: EmbeddingMatcher | None = None

        self._lock = RLock()
    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._matcher is not None

    def invalidate(self) -> None:
        """Discard the current cached matcher."""

        with self._lock:
            self._matcher = None

    @contextmanager
    def mutation(self, db: Session, *, invalidate: bool = True) -> Iterator[None]:
        """Commit a mutation and invalidate the cache atomically."""

        with self._lock:
            try:
                yield
                db.commit()
            except Exception:
                db.rollback()
                raise
            else:
                if invalidate:
                    self._matcher = None

    def _load_matcher(
        self,
        db: Session,
    ) -> EmbeddingMatcher:
        """Build a matcher from eligible employees."""

        statement = (
            select(
                Embedding.employee_id,
                Embedding.vector,
            )
            .join(
                Employee,
                Employee.id == Embedding.employee_id,
            )
            .where(
                Employee.active.is_(True),
                Employee.consent_withdrawn_at.is_(None),
            )
            .order_by(Embedding.id)
        )

        rows = db.execute(statement).all()

        employee_ids = []
        embeddings = []

        for employee_id, data in rows:
            employee_ids.append(employee_id)
            embeddings.append(
                bytes_to_embedding(data)
            )

        return EmbeddingMatcher(
        employee_ids=employee_ids,
        embeddings=embeddings,
        threshold=self._threshold,
        margin=self._margin,
    )

    def _get_matcher(
        self,
        db: Session,
    ) -> EmbeddingMatcher:
        if self._matcher is None:
            self._matcher = self._load_matcher(db)

        return self._matcher

    def size(self, db: Session) -> int:
        """Return the number of eligible embeddings."""

        with self._lock:
            return self._get_matcher(db).size

    def match_embedding(
        self,
        db: Session,
        embedding: NDArray,
    ) -> tuple[int | None, float]:
        """Match an embedding against eligible employees."""

        with self._lock:
            matcher = self._get_matcher(db)

            return matcher.match_embedding(embedding)
