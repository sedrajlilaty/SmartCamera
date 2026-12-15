
import cv2
import numpy as np
import pytest

from backend.models import (
    Employee,
    Embedding,
    utc_now,
)
from backend.recognition.cache import EmbeddingCache
from backend.recognition.embeddings import (
    embedding_to_bytes,
)
from backend.recognition.service import (
    RecognitionResult,
    RecognitionService,
    RecognitionStatus,
)


def make_vector(index: int = 0):
    vector = np.zeros(
        128,
        dtype=np.float32,
    )

    vector[index] = 1.0

    return vector


def make_jpeg() -> bytes:
    frame = np.zeros(
        (48, 64, 3),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
    )

    assert success

    return encoded.tobytes()


class FakeFaceEngine:
    """Deterministic engine for recognition tests."""

    def __init__(
        self,
        face_count: int = 1,
        embedding=None,
    ):
        self.face_count = face_count

        self.embedding = (
            make_vector(0)
            if embedding is None
            else embedding
        )

        self.detect_calls = 0
        self.embedding_calls = 0

    def detect(self, frame):
        self.detect_calls += 1

        return np.zeros(
            (self.face_count, 15),
            dtype=np.float32,
        )

    def get_embedding(self, frame, face):
        self.embedding_calls += 1

        return self.embedding.reshape(1, 128)


@pytest.fixture
def enrolled_employee(db):
    employee = Employee(
        name="Synthetic Test Employee",
        active=True,
        consent_at=utc_now(),
    )

    db.add(employee)
    db.flush()

    db.add(
        Embedding(
            employee_id=employee.id,
            vector=embedding_to_bytes(
                make_vector(0)
            ),
        )
    )

    db.commit()

    return employee


def test_invalid_frame(db):
    engine = FakeFaceEngine()

    service = RecognitionService(
        engine,
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        b"invalid",
    )

    assert result.status == (
        RecognitionStatus.INVALID_FRAME
    )

    assert result.employee_id is None
    assert result.score is None
    assert engine.detect_calls == 0


def test_frame_too_large(db):
    engine = FakeFaceEngine()

    service = RecognitionService(
        engine,
        EmbeddingCache(),
        max_frame_bytes=10,
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.FRAME_TOO_LARGE
    )

    assert engine.detect_calls == 0


def test_no_face(db):
    engine = FakeFaceEngine(face_count=0)

    service = RecognitionService(
        engine,
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.NO_FACE
    )

    assert result.face_count == 0
    assert engine.embedding_calls == 0


def test_multiple_faces(db):
    engine = FakeFaceEngine(face_count=2)

    service = RecognitionService(
        engine,
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.MULTIPLE_FACES
    )

    assert result.face_count == 2
    assert result.employee_id is None
    assert engine.embedding_calls == 0


def test_recognized_employee(
    db,
    enrolled_employee,
):
    engine = FakeFaceEngine()

    service = RecognitionService(
        engine,
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.MATCHED
    )

    assert result.employee_id == (
        enrolled_employee.id
    )

    assert result.score == pytest.approx(1.0)
    assert result.face_count == 1

    assert engine.detect_calls == 1
    assert engine.embedding_calls == 1


def test_unknown_face(
    db,
    enrolled_employee,
):
    engine = FakeFaceEngine(
        embedding=make_vector(1)
    )

    service = RecognitionService(
        engine,
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.UNKNOWN
    )

    assert result.employee_id is None
    assert result.score == pytest.approx(0.0)


def test_empty_database(db):
    service = RecognitionService(
        FakeFaceEngine(),
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.UNKNOWN
    )

    assert result.employee_id is None


def test_inactive_employee(
    db,
    enrolled_employee,
):
    enrolled_employee.active = False
    db.commit()

    service = RecognitionService(
        FakeFaceEngine(),
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.UNKNOWN
    )


def test_withdrawn_consent(
    db,
    enrolled_employee,
):
    enrolled_employee.consent_withdrawn_at = (
        utc_now()
    )

    db.commit()

    service = RecognitionService(
        FakeFaceEngine(),
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.UNKNOWN
    )


def test_cache_invalidation_affects_recognition(
    db,
    enrolled_employee,
):
    cache = EmbeddingCache()

    service = RecognitionService(
        FakeFaceEngine(),
        cache,
    )

    first = service.process_frame(
        db,
        make_jpeg(),
    )

    assert first.status == (
        RecognitionStatus.MATCHED
    )

    with cache.mutation(db):
        enrolled_employee.active = False

    second = service.process_frame(
        db,
        make_jpeg(),
    )

    assert second.status == (
        RecognitionStatus.UNKNOWN
    )


def test_no_face_does_not_load_cache(db):
    cache = EmbeddingCache()

    service = RecognitionService(
        FakeFaceEngine(face_count=0),
        cache,
    )

    service.process_frame(db, make_jpeg())

    assert cache.is_loaded is False


def test_multiple_faces_do_not_load_cache(db):
    cache = EmbeddingCache()

    service = RecognitionService(
        FakeFaceEngine(face_count=2),
        cache,
    )

    service.process_frame(db, make_jpeg())

    assert cache.is_loaded is False


def test_recognition_does_not_save_attendance(
    db,
    enrolled_employee,
):
    from sqlalchemy import func, select
    from backend.models import AttendanceEvent

    service = RecognitionService(
        FakeFaceEngine(),
        EmbeddingCache(),
    )

    result = service.process_frame(
        db,
        make_jpeg(),
    )

    assert result.status == (
        RecognitionStatus.MATCHED
    )

    count = db.scalar(
        select(func.count()).select_from(
            AttendanceEvent
        )
    )

    assert count == 0


def test_result_is_immutable():
    result = RecognitionResult(
        status=RecognitionStatus.NO_FACE
    )

    with pytest.raises(AttributeError):
        result.employee_id = 10


@pytest.mark.parametrize(
    "max_bytes,max_pixels",
    [(0, 100), (100, 0)],
)
def test_invalid_service_limits(
    max_bytes,
    max_pixels,
):
    with pytest.raises(ValueError):
        RecognitionService(
            FakeFaceEngine(),
            EmbeddingCache(),
            max_frame_bytes=max_bytes,
            max_frame_pixels=max_pixels,
        )
