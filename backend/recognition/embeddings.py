
import numpy as np
from numpy.typing import NDArray


EMBEDDING_DIM = 128
EMBEDDING_DTYPE = np.dtype("<f4")
EMBEDDING_BYTES = EMBEDDING_DIM * EMBEDDING_DTYPE.itemsize


def validate_embedding(
    embedding: NDArray,
) -> NDArray[np.float32]:
    """Validate an embedding and return a flat float32 vector."""

    if not isinstance(embedding, np.ndarray):
        raise TypeError("Embedding must be a NumPy array")

    if embedding.shape not in (
        (EMBEDDING_DIM,),
        (1, EMBEDDING_DIM),
    ):
        raise ValueError(
            "Embedding must have shape (128,) or (1, 128)"
        )

    if embedding.dtype.kind != "f":
        raise ValueError("Embedding must contain floating-point values")

    with np.errstate(over="ignore", invalid="ignore"):
        vector = embedding.astype(
            EMBEDDING_DTYPE,
            copy=True,
        ).reshape(EMBEDDING_DIM)

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Embedding must contain only finite values"
        )

    if not np.any(vector):
        raise ValueError("Embedding cannot be a zero vector")

    return vector


def embedding_to_bytes(embedding: NDArray) -> bytes:
    """Serialize a valid embedding into 512 bytes."""

    vector = validate_embedding(embedding)

    return vector.tobytes(order="C")


def bytes_to_embedding(data: bytes) -> NDArray[np.float32]:
    """Deserialize and validate a stored embedding."""

    if not isinstance(data, bytes):
        raise TypeError("Embedding data must be bytes")

    if len(data) != EMBEDDING_BYTES:
        raise ValueError(
            f"Embedding data must contain exactly "
            f"{EMBEDDING_BYTES} bytes"
        )

    vector = np.frombuffer(
        data,
        dtype=EMBEDDING_DTYPE,
    )

    return validate_embedding(vector)
