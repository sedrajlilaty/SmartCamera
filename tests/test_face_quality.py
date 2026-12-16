import numpy as np
from backend.recognition.quality import assess_face


def test_dark_face_rejected():
    assert not assess_face(np.zeros((100,100,3), dtype=np.uint8), np.array([0,0,100,100]))


def test_textured_face_accepted():
    frame = np.random.default_rng(42).integers(50,200,(100,100,3),dtype=np.uint8)
    assert assess_face(frame, np.array([0,0,100,100]))
