
import numpy as np
from numpy.typing import NDArray

from config import MATCH_THRESHOLD

from backend.recognition.embeddings import (
    EMBEDDING_DIM,
    validate_embedding,
)


def normalize_embedding(
    embedding: NDArray,
) -> NDArray[np.float64]:
    """Return a unit-length embedding."""

    vector = validate_embedding(embedding).astype(
        np.float64
    )

    norm = np.linalg.norm(vector)

    return vector / norm


class EmbeddingMatcher:
    """Match face embeddings against enrolled employees."""

    def __init__(
        self,
        employee_ids: list[int],
        embeddings: list[NDArray],
        threshold: float = MATCH_THRESHOLD,
    ) -> None:

        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite")

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "Threshold must be between 0 and 1"
            )

        if len(employee_ids) != len(embeddings):
            raise ValueError(
                "Each embedding must have an employee ID"
            )

        self.threshold = float(threshold)

        self._employee_ids = np.array(
            employee_ids,
            dtype=np.int64,
        )

        if embeddings:
            self._matrix = np.stack([
                normalize_embedding(embedding)
                for embedding in embeddings
            ])
        else:
            self._matrix = np.empty(
                (0, EMBEDDING_DIM),
                dtype=np.float64,
            )

    @property
    def size(self) -> int:
        """Return the number of stored embeddings."""

        return len(self._employee_ids)

    def similarities(
        self,
        embedding: NDArray,
    ) -> NDArray[np.float64]:
        """Calculate cosine similarities in one operation."""

        query = normalize_embedding(embedding)

        scores = self._matrix @ query

        return np.clip(scores, -1.0, 1.0)

    def match_embedding(
        self,
        embedding: NDArray,
    ) -> tuple[int | None, float]:
        """Return the best employee ID and similarity score."""

        scores = self.similarities(embedding)

        if scores.size == 0:
            return None, 0.0

        best_index = int(np.argmax(scores))

        best_score = float(scores[best_index])

        if best_score < self.threshold:
            return None, best_score

        best_employee_id = int(
            self._employee_ids[best_index]
        )

        return best_employee_id, best_score
