from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep

import numpy as np
import pytest

from backend.recognition.lazy_engine import LazyFaceEngine


class FakeFaceEngine:
    def detect(self, frame):
        return [np.ones(15, dtype=np.float32)]

    def get_embedding(self, frame, face):
        return np.ones((1, 128), dtype=np.float32)


@pytest.fixture
def frame():
    return np.zeros((100, 100, 3), dtype=np.uint8)


def test_engine_is_not_loaded_initially():
    engine = LazyFaceEngine(FakeFaceEngine)

    assert engine.is_loaded is False


def test_engine_loads_on_first_detection(frame):
    engine = LazyFaceEngine(FakeFaceEngine)

    faces = engine.detect(frame)

    assert engine.is_loaded is True
    assert len(faces) == 1


def test_engine_loads_on_first_embedding(frame):
    engine = LazyFaceEngine(FakeFaceEngine)
    face = np.ones(15, dtype=np.float32)

    embedding = engine.get_embedding(frame, face)

    assert engine.is_loaded is True
    assert embedding.shape == (1, 128)
    assert embedding.dtype == np.float32


def test_factory_is_called_only_once(frame):
    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        return FakeFaceEngine()

    engine = LazyFaceEngine(factory)

    for _ in range(10):
        engine.detect(frame)

    assert calls == 1


def test_concurrent_initialization(frame):
    calls = 0
    lock = Lock()

    def factory():
        nonlocal calls

        with lock:
            calls += 1

        sleep(0.02)

        return FakeFaceEngine()

    engine = LazyFaceEngine(factory)

    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(
            executor.map(
                lambda _: engine.detect(frame),
                range(20),
            )
        )

    assert calls == 1
    assert len(results) == 20
    assert engine.is_loaded is True


def test_failed_initialization_can_be_retried(frame):
    calls = 0

    def factory():
        nonlocal calls
        calls += 1

        if calls == 1:
            raise RuntimeError("Model loading failed")

        return FakeFaceEngine()

    engine = LazyFaceEngine(factory)

    with pytest.raises(RuntimeError):
        engine.detect(frame)

    assert engine.is_loaded is False

    engine.detect(frame)

    assert engine.is_loaded is True
    assert calls == 2


def test_engine_instances_are_isolated(frame):
    first = LazyFaceEngine(FakeFaceEngine)
    second = LazyFaceEngine(FakeFaceEngine)

    first.detect(frame)

    assert first.is_loaded is True
    assert second.is_loaded is False