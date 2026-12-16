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
    """Match embeddings and reject ambiguous identities."""

    def __init__(
        self,
        employee_ids: list[int],
        embeddings: list[NDArray],
        threshold: float = MATCH_THRESHOLD,
        margin: float = 0.05,
    ) -> None:

        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite")

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "Threshold must be between 0 and 1"
            )

        if not np.isfinite(margin):
            raise ValueError("Margin must be finite")

        if not 0.0 <= margin <= 1.0:
            raise ValueError(
                "Margin must be between 0 and 1"
            )

        if len(employee_ids) != len(embeddings):
            raise ValueError(
                "Each embedding must have an employee ID"
            )

        self.threshold = float(threshold)
        self.margin = float(margin)

        self._employee_ids = np.array(
            employee_ids,
            dtype=np.int64,
        )

        (
            self._unique_ids,
            self._identity_indices,
        ) = np.unique(
            self._employee_ids,
            return_inverse=True,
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

    @property
    def identity_count(self) -> int:
        """Return the number of distinct employees."""

        return len(self._unique_ids)

    def similarities(
        self,
        embedding: NDArray,
    ) -> NDArray[np.float64]:
        """Calculate cosine similarities."""

        query = normalize_embedding(embedding)

        scores = self._matrix @ query

        return np.clip(scores, -1.0, 1.0)

    def identity_similarities(
        self,
        embedding: NDArray,
    ) -> NDArray[np.float64]:
        """Calculate the highest score for each employee."""

        scores = self.similarities(embedding)

        identity_scores = np.full(
            self.identity_count,
            -np.inf,
            dtype=np.float64,
        )

        np.maximum.at(
            identity_scores,
            self._identity_indices,
            scores,
        )

        return identity_scores

    def match_embedding(
        self,
        embedding: NDArray,
    ) -> tuple[int | None, float]:
        """Return a match only when the identity is unambiguous."""

        scores = self.identity_similarities(embedding)

        if scores.size == 0:
            return None, 0.0

        best_index = int(np.argmax(scores))

        best_score = float(scores[best_index])

        if best_score < self.threshold:
            return None, best_score

        if scores.size > 1:

            second_score = float(
                np.partition(scores, -2)[-2]
            )

            score_margin = best_score - second_score

            if score_margin <= 0.0:
                return None, best_score

            if score_margin < self.margin:
                return None, best_score

        employee_id = int(
            self._unique_ids[best_index]
        )

        return employee_id, best_score
