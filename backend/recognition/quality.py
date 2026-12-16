import cv2
import numpy as np


def assess_face(frame: np.ndarray, face: np.ndarray, *, min_size: int = 60, min_brightness: float = 35, max_brightness: float = 220, min_sharpness: float = 40) -> bool:
    """Provisional quality gate, not a liveness detector."""
    if len(face) < 4 or not np.isfinite(face[:4]).all():
        return False
    x, y, w, h = map(int, face[:4])
    if min(w, h) < min_size or x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
        return False
    gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    return bool(min_brightness <= gray.mean() <= max_brightness and cv2.Laplacian(gray, cv2.CV_64F).var() >= min_sharpness)
