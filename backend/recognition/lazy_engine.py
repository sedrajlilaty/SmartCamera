from collections.abc import Callable, Sequence
from threading import RLock

import numpy as np
from numpy.typing import NDArray

from backend.recognition.service import FaceEngineProtocol


def create_face_engine() -> FaceEngineProtocol:
    from face_engine import FaceEngine

    return FaceEngine()


class LazyFaceEngine:
    """Initialize the face engine only when it is needed."""

    def __init__(
        self,
        factory: Callable[[], FaceEngineProtocol] = create_face_engine,
    ) -> None:
        self._factory = factory
        self._engine: FaceEngineProtocol | None = None
        self._lock = RLock()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._engine is not None

    def _get_engine(self) -> FaceEngineProtocol:
        with self._lock:
            if self._engine is None:
                self._engine = self._factory()

            return self._engine

    def detect(
        self,
        frame: NDArray[np.uint8],
    ) -> Sequence[NDArray] | NDArray:

        with self._lock:
            return self._get_engine().detect(frame)

    def get_embedding(
        self,
        frame: NDArray[np.uint8],
        face: NDArray,
    ) -> NDArray:

        with self._lock:
            return self._get_engine().get_embedding(
                frame,
                face,
            )