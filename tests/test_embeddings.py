
import numpy as np
import pytest

from backend.recognition.embeddings import (
    EMBEDDING_BYTES,
    validate_embedding,
    embedding_to_bytes,
    bytes_to_embedding,
)


def make_embedding():
    return np.linspace(
        0.1, 1.0, 128, dtype=np.float32
    )


@pytest.mark.parametrize("shape", [(128,), (1, 128)])
def test_valid_embedding(shape):
    embedding = make_embedding().reshape(shape)

    result = validate_embedding(embedding)

    assert result.shape == (128,)
    assert result.dtype == np.float32


def test_serialized_size():
    data = embedding_to_bytes(make_embedding())

    assert isinstance(data, bytes)
    assert len(data) == EMBEDDING_BYTES == 512


def test_serialization_round_trip():
    original = make_embedding()

    data = embedding_to_bytes(original)
    restored = bytes_to_embedding(data)

    np.testing.assert_array_equal(original, restored)


@pytest.mark.parametrize(
    "shape",
    [(127,), (129,), (2, 128), (128, 1)],
)
def test_invalid_shape(shape):
    embedding = np.ones(shape, dtype=np.float32)

    with pytest.raises(ValueError):
        validate_embedding(embedding)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_values(value):
    embedding = make_embedding()
    embedding[0] = value

    with pytest.raises(ValueError):
        validate_embedding(embedding)


def test_zero_embedding():
    embedding = np.zeros(128, dtype=np.float32)

    with pytest.raises(ValueError):
        validate_embedding(embedding)


def test_invalid_array_type():
    with pytest.raises(TypeError):
        validate_embedding([1.0] * 128)


def test_invalid_dtype():
    embedding = np.ones(128, dtype=np.int32)

    with pytest.raises(ValueError):
        validate_embedding(embedding)


@pytest.mark.parametrize("size", [0, 511, 513])
def test_invalid_byte_length(size):
    with pytest.raises(ValueError):
        bytes_to_embedding(bytes(size))


def test_invalid_byte_type():
    with pytest.raises(TypeError):
        bytes_to_embedding("invalid")


def test_corrupted_embedding():
    embedding = make_embedding()
    embedding[0] = np.nan

    with pytest.raises(ValueError):
        bytes_to_embedding(embedding.tobytes())


def test_deserialized_embedding_is_writable():
    original = make_embedding()
    restored = bytes_to_embedding(
        embedding_to_bytes(original)
    )

    assert restored.flags.writeable

    restored[0] = 0.5

    assert original[0] != restored[0]


def test_float64_overflow():
    embedding = np.full(
        128, 1e100, dtype=np.float64
    )

    with pytest.raises(ValueError):
        validate_embedding(embedding)
