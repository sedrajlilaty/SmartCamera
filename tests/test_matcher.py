
import numpy as np
import pytest

from backend.recognition.matcher import (
    EmbeddingMatcher,
    normalize_embedding,
)


def make_vector(index: int):
    vector = np.zeros(128, dtype=np.float32)
    vector[index] = 1.0
    return vector


def test_normalized_embedding():
    vector = make_vector(0) * 5

    result = normalize_embedding(vector)

    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_identical_embeddings():
    vector = make_vector(0)

    matcher = EmbeddingMatcher(
        [1],
        [vector],
    )

    employee_id, score = matcher.match_embedding(vector)

    assert employee_id == 1
    assert score == pytest.approx(1.0)


def test_orthogonal_embeddings():
    matcher = EmbeddingMatcher(
        [1],
        [make_vector(0)],
    )

    employee_id, score = matcher.match_embedding(
        make_vector(1)
    )

    assert employee_id is None
    assert score == pytest.approx(0.0)


def test_opposite_embeddings():
    vector = make_vector(0)

    matcher = EmbeddingMatcher(
        [1],
        [vector],
    )

    employee_id, score = matcher.match_embedding(-vector)

    assert employee_id is None
    assert score == pytest.approx(-1.0)


def test_best_employee_is_selected():
    matcher = EmbeddingMatcher(
        [10, 20, 30],
        [
            make_vector(0),
            make_vector(1),
            make_vector(2),
        ],
    )

    employee_id, score = matcher.match_embedding(
        make_vector(1)
    )

    assert employee_id == 20
    assert score == pytest.approx(1.0)


def test_multiple_embeddings_per_employee():
    matcher = EmbeddingMatcher(
        [10, 10, 20],
        [
            make_vector(0),
            make_vector(1),
            make_vector(2),
        ],
    )

    employee_id, score = matcher.match_embedding(
        make_vector(1)
    )

    assert employee_id == 10
    assert score == pytest.approx(1.0)


def test_empty_matcher():
    matcher = EmbeddingMatcher([], [])

    assert matcher.size == 0

    assert matcher.match_embedding(
        make_vector(0)
    ) == (None, 0.0)


def test_matcher_size():
    matcher = EmbeddingMatcher(
        [1, 1, 2],
        [
            make_vector(0),
            make_vector(1),
            make_vector(2),
        ],
    )

    assert matcher.size == 3


def test_threshold_rejects_low_similarity():
    query = make_vector(0) + make_vector(1)

    matcher = EmbeddingMatcher(
        [1],
        [make_vector(0)],
        threshold=0.8,
    )

    employee_id, score = matcher.match_embedding(query)

    assert employee_id is None
    assert score == pytest.approx(1 / np.sqrt(2))


def test_threshold_accepts_valid_similarity():
    query = make_vector(0) + make_vector(1)

    matcher = EmbeddingMatcher(
        [1],
        [make_vector(0)],
        threshold=0.6,
    )

    employee_id, score = matcher.match_embedding(query)

    assert employee_id == 1
    assert score == pytest.approx(1 / np.sqrt(2))


def test_threshold_boundary():
    vector = make_vector(0)

    matcher = EmbeddingMatcher(
        [1],
        [vector],
        threshold=1.0,
    )

    assert matcher.match_embedding(vector) == (1, 1.0)


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, np.inf],
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        EmbeddingMatcher([], [], threshold=threshold)


def test_mismatched_employee_ids():
    with pytest.raises(ValueError):
        EmbeddingMatcher(
            [1, 2],
            [make_vector(0)],
        )


def test_invalid_stored_embedding():
    with pytest.raises(ValueError):
        EmbeddingMatcher(
            [1],
            [np.zeros(128, dtype=np.float32)],
        )


def test_invalid_query_embedding():
    matcher = EmbeddingMatcher(
        [1],
        [make_vector(0)],
    )

    with pytest.raises(ValueError):
        matcher.match_embedding(
            np.zeros(128, dtype=np.float32)
        )


def test_sface_embedding_shape():
    matcher = EmbeddingMatcher(
        [1],
        [make_vector(0).reshape(1, 128)],
    )

    employee_id, score = matcher.match_embedding(
        make_vector(0).reshape(1, 128)
    )

    assert employee_id == 1
    assert score == pytest.approx(1.0)


def test_vectorized_similarity():
    matcher = EmbeddingMatcher(
        [1, 2, 3],
        [
            make_vector(0),
            make_vector(1),
            -make_vector(0),
        ],
    )

    scores = matcher.similarities(make_vector(0))

    np.testing.assert_allclose(
        scores,
        [1.0, 0.0, -1.0],
    )


def test_vectorized_matches_manual_cosine():
    rng = np.random.default_rng(42)

    embeddings = [
        rng.normal(size=128).astype(np.float32)
        for _ in range(20)
    ]

    query = rng.normal(size=128).astype(np.float32)

    matcher = EmbeddingMatcher(
        list(range(1, 21)),
        embeddings,
    )

    expected = [
        np.dot(vector, query)
        / (
            np.linalg.norm(vector)
            * np.linalg.norm(query)
        )
        for vector in embeddings
    ]

    np.testing.assert_allclose(
        matcher.similarities(query),
        expected,
        atol=1e-6,
    )
def make_margin_embedding(
    similarity: float,
    axis: int = 1,
) -> np.ndarray:

    vector = np.zeros(128, dtype=np.float32)

    vector[0] = similarity

    vector[axis] = np.sqrt(
        1.0 - similarity ** 2
    )

    return vector


def test_margin_rejects_ambiguous_identity():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 2],
        embeddings=[
            make_margin_embedding(0.91),
            make_margin_embedding(0.89),
        ],
        threshold=0.6,
        margin=0.05,
    )

    employee_id, score = matcher.match_embedding(query)

    assert employee_id is None
    assert score == pytest.approx(0.91)


def test_margin_accepts_clear_identity():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 2],
        embeddings=[
            make_margin_embedding(0.91),
            make_margin_embedding(0.70),
        ],
        threshold=0.6,
        margin=0.05,
    )

    employee_id, score = matcher.match_embedding(query)

    assert employee_id == 1
    assert score == pytest.approx(0.91)


def test_margin_ignores_same_employee_competition():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 1, 2],
        embeddings=[
            make_margin_embedding(0.95),
            make_margin_embedding(0.94),
            make_margin_embedding(0.70),
        ],
        margin=0.05,
    )

    employee_id, _ = matcher.match_embedding(query)

    assert employee_id == 1


def test_margin_rejects_exact_identity_tie():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 2],
        embeddings=[
            make_margin_embedding(0.90),
            make_margin_embedding(0.90),
        ],
        margin=0.0,
    )

    employee_id, _ = matcher.match_embedding(query)

    assert employee_id is None


def test_margin_accepts_single_identity():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 1],
        embeddings=[
            make_margin_embedding(0.90),
            make_margin_embedding(0.89),
        ],
        margin=0.05,
    )

    employee_id, _ = matcher.match_embedding(query)

    assert employee_id == 1


def test_margin_does_not_override_threshold():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 2],
        embeddings=[
            make_margin_embedding(0.50),
            make_margin_embedding(0.10),
        ],
        threshold=0.6,
        margin=0.05,
    )

    employee_id, _ = matcher.match_embedding(query)

    assert employee_id is None


def test_identity_count():

    matcher = EmbeddingMatcher(
        employee_ids=[1, 1, 2, 2, 3],
        embeddings=[
            make_margin_embedding(0.8)
            for _ in range(5)
        ],
    )

    assert matcher.size == 5
    assert matcher.identity_count == 3


def test_identity_similarities_use_maximum():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[1, 1, 2, 2],
        embeddings=[
            make_margin_embedding(0.70),
            make_margin_embedding(0.90),
            make_margin_embedding(0.60),
            make_margin_embedding(0.80),
        ],
    )

    scores = matcher.identity_similarities(query)

    np.testing.assert_allclose(
        scores,
        [0.90, 0.80],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "margin",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_identity_margin(margin):

    with pytest.raises(ValueError):

        EmbeddingMatcher(
            employee_ids=[],
            embeddings=[],
            margin=margin,
        )


def test_margin_is_independent_of_embedding_order():

    query = make_margin_embedding(1.0)

    matcher = EmbeddingMatcher(
        employee_ids=[3, 1, 2, 1],
        embeddings=[
            make_margin_embedding(0.30),
            make_margin_embedding(0.85),
            make_margin_embedding(0.60),
            make_margin_embedding(0.95),
        ],
    )

    employee_id, score = matcher.match_embedding(query)

    assert employee_id == 1
    assert score == pytest.approx(0.95)