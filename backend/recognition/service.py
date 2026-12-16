from dataclasses import dataclass
from enum import StrEnum
from threading import RLock
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray
from sqlalchemy.orm import Session

from backend.recognition.cache import EmbeddingCache
from backend.recognition.frames import (
    DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_MAX_FRAME_PIXELS,
    FrameTooLargeError,
    InvalidFrameError,
    decode_frame,
)


class FaceEngineProtocol(Protocol):
    """Interface required from a face recognition engine."""

    def detect(
        self,
        frame: NDArray[np.uint8],
    ) -> Sequence[NDArray] | NDArray:
        ...

    def get_embedding(
        self,
        frame: NDArray[np.uint8],
        face: NDArray,
    ) -> NDArray:
        ...


class RecognitionStatus(StrEnum):
    INVALID_FRAME = "invalid_frame"
    FRAME_TOO_LARGE = "frame_too_large"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    UNKNOWN = "unknown"
    MATCHED = "matched"


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """Internal result of processing one camera frame."""

    status: RecognitionStatus
    employee_id: int | None = None
    score: float | None = None
    face_count: int = 0


class RecognitionService:
    """Coordinate frame decoding, detection and matching."""

    def __init__(
        self,
        engine: FaceEngineProtocol,
        cache: EmbeddingCache,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        max_frame_pixels: int = DEFAULT_MAX_FRAME_PIXELS,
        quality_check=None,
    ) -> None:

        if max_frame_bytes <= 0:
            raise ValueError(
                "max_frame_bytes must be positive"
            )

        if max_frame_pixels <= 0:
            raise ValueError(
                "max_frame_pixels must be positive"
            )

        self._quality_check = quality_check
        self._engine = engine
        self._cache = cache

        self._max_frame_bytes = max_frame_bytes
        self._max_frame_pixels = max_frame_pixels

        self._engine_lock = RLock()

    def process_frame(
        self,
        db: Session,
        data: bytes,
    ) -> RecognitionResult:

        try:
            frame = decode_frame(
                data,
                max_bytes=self._max_frame_bytes,
                max_pixels=self._max_frame_pixels,
            )

        except FrameTooLargeError:
            return RecognitionResult(
                status=RecognitionStatus.FRAME_TOO_LARGE
            )

        except InvalidFrameError:
            return RecognitionResult(
                status=RecognitionStatus.INVALID_FRAME
            )

        with self._engine_lock:

            faces = self._engine.detect(frame)

            face_count = len(faces)

            if face_count == 0:
                return RecognitionResult(
                    status=RecognitionStatus.NO_FACE
                )

            if face_count > 1:
                return RecognitionResult(
                    status=RecognitionStatus.MULTIPLE_FACES,
                    face_count=face_count,
                )

            if self._quality_check is not None and not self._quality_check(frame, faces[0]):
                return RecognitionResult(status=RecognitionStatus.UNKNOWN, face_count=1)
            embedding = self._engine.get_embedding(
                frame,
                faces[0],
            )

        employee_id, score = (
            self._cache.match_embedding(
                db,
                embedding,
            )
        )

        if employee_id is None:
            return RecognitionResult(
                status=RecognitionStatus.UNKNOWN,
                score=score,
                face_count=1,
            )

        return RecognitionResult(
            status=RecognitionStatus.MATCHED,
            employee_id=employee_id,
            score=score,
            face_count=1,
        )
