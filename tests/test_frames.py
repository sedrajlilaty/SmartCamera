
import cv2
import numpy as np
import pytest

from backend.recognition.frames import (
    FrameTooLargeError,
    InvalidFrameError,
    decode_frame,
    jpeg_dimensions,
)


def make_jpeg(
    width: int = 64,
    height: int = 48,
) -> bytes:

    frame = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
    )

    assert success

    return encoded.tobytes()


def test_decode_valid_jpeg():
    frame = decode_frame(make_jpeg())

    assert frame.shape == (48, 64, 3)
    assert frame.dtype == np.uint8


def test_jpeg_dimensions():
    assert jpeg_dimensions(
        make_jpeg(80, 60)
    ) == (80, 60)


def test_empty_frame():
    with pytest.raises(InvalidFrameError):
        decode_frame(b"")


def test_invalid_frame_type():
    with pytest.raises(InvalidFrameError):
        decode_frame("not bytes")


def test_random_bytes():
    with pytest.raises(InvalidFrameError):
        decode_frame(b"not an image")


def test_corrupted_jpeg():
    with pytest.raises(InvalidFrameError):
        decode_frame(
            b"\xff\xd8invalid-data\xff\xd9"
        )


def test_truncated_jpeg():
    data = make_jpeg()

    with pytest.raises(InvalidFrameError):
        decode_frame(data[:-2])


def test_png_is_rejected():
    frame = np.zeros(
        (32, 32, 3),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        ".png",
        frame,
    )

    assert success

    with pytest.raises(InvalidFrameError):
        decode_frame(encoded.tobytes())


def test_frame_byte_limit():
    data = make_jpeg()

    with pytest.raises(FrameTooLargeError):
        decode_frame(
            data,
            max_bytes=len(data) - 1,
        )


def test_frame_byte_limit_boundary():
    data = make_jpeg()

    frame = decode_frame(
        data,
        max_bytes=len(data),
    )

    assert frame.shape == (48, 64, 3)


def test_frame_pixel_limit():
    data = make_jpeg(100, 100)

    with pytest.raises(FrameTooLargeError):
        decode_frame(
            data,
            max_pixels=9999,
        )


def test_frame_pixel_limit_boundary():
    data = make_jpeg(100, 100)

    frame = decode_frame(
        data,
        max_pixels=10000,
    )

    assert frame.shape == (100, 100, 3)


def test_oversized_frame_rejected_before_decode(
    monkeypatch,
):
    data = make_jpeg(100, 100)

    def unexpected_decode(*args, **kwargs):
        pytest.fail(
            "Oversized image must not be decoded"
        )

    monkeypatch.setattr(
        cv2,
        "imdecode",
        unexpected_decode,
    )

    with pytest.raises(FrameTooLargeError):
        decode_frame(
            data,
            max_pixels=100,
        )


def test_decoder_returns_none(monkeypatch):
    data = make_jpeg()

    monkeypatch.setattr(
        cv2,
        "imdecode",
        lambda *args: None,
    )

    with pytest.raises(InvalidFrameError):
        decode_frame(data)


def test_opencv_decoding_error(monkeypatch):
    data = make_jpeg()

    def failing_decoder(*args):
        raise cv2.error("Simulated decoder failure")

    monkeypatch.setattr(
        cv2,
        "imdecode",
        failing_decoder,
    )

    with pytest.raises(InvalidFrameError):
        decode_frame(data)


def test_grayscale_jpeg_converted_to_bgr():
    frame = np.zeros(
        (32, 32),
        dtype=np.uint8,
    )

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
    )

    assert success

    decoded = decode_frame(encoded.tobytes())

    assert decoded.shape == (32, 32, 3)


@pytest.mark.parametrize(
    "max_bytes,max_pixels",
    [(0, 100), (100, 0), (-1, 100), (100, -1)],
)
def test_invalid_frame_limits(
    max_bytes,
    max_pixels,
):
    with pytest.raises(ValueError):
        decode_frame(
            make_jpeg(),
            max_bytes=max_bytes,
            max_pixels=max_pixels,
        )
