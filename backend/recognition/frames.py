
import cv2
import numpy as np
from numpy.typing import NDArray


DEFAULT_MAX_FRAME_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_FRAME_PIXELS = 1920 * 1080


class InvalidFrameError(ValueError):
    """The supplied frame is not a valid JPEG image."""


class FrameTooLargeError(ValueError):
    """The supplied frame exceeds the configured limits."""


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read JPEG dimensions before allocating decoded pixels."""

    position = 2

    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3,
        0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB,
        0xCD, 0xCE, 0xCF,
    }

    while position < len(data):
        if data[position] != 0xFF:
            break

        while (
            position < len(data)
            and data[position] == 0xFF
        ):
            position += 1

        if position >= len(data):
            break

        marker = data[position]
        position += 1

        if marker in (0xDA, 0xD9):
            break

        if position + 2 > len(data):
            break

        length = int.from_bytes(
            data[position:position + 2],
            "big",
        )

        if length < 2 or position + length > len(data):
            break

        if marker in sof_markers:
            if length < 8:
                break

            height = int.from_bytes(
                data[position + 3:position + 5],
                "big",
            )

            width = int.from_bytes(
                data[position + 5:position + 7],
                "big",
            )

            if width <= 0 or height <= 0:
                break

            return width, height

        position += length

    raise InvalidFrameError(
        "JPEG dimensions could not be determined"
    )


def decode_frame(
    data: bytes,
    max_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_pixels: int = DEFAULT_MAX_FRAME_PIXELS,
) -> NDArray[np.uint8]:
    """Decode a bounded JPEG frame entirely in memory."""

    if max_bytes <= 0 or max_pixels <= 0:
        raise ValueError("Frame limits must be positive")

    if not isinstance(data, bytes):
        raise InvalidFrameError(
            "Frame must contain bytes"
        )

    if not data:
        raise InvalidFrameError("Frame is empty")

    if len(data) > max_bytes:
        raise FrameTooLargeError(
            "Frame exceeds the maximum byte size"
        )

    if not (
        data.startswith(b"\xff\xd8")
        and data.endswith(b"\xff\xd9")
    ):
        raise InvalidFrameError(
            "Only JPEG frames are accepted"
        )

    width, height = jpeg_dimensions(data)

    if width * height > max_pixels:
        raise FrameTooLargeError(
            "Frame exceeds the maximum pixel count"
        )

    buffer = np.frombuffer(data, dtype=np.uint8)

    try:
        frame = cv2.imdecode(
            buffer,
            cv2.IMREAD_COLOR,
        )
    except cv2.error as exc:
        raise InvalidFrameError(
            "JPEG decoding failed"
        ) from exc

    if frame is None or frame.size == 0:
        raise InvalidFrameError(
            "JPEG decoding failed"
        )

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise InvalidFrameError(
            "Expected a three-channel BGR image"
        )

    if frame.dtype != np.uint8:
        raise InvalidFrameError(
            "Invalid frame data type"
        )

    height, width = frame.shape[:2]

    if height * width > max_pixels:
        raise FrameTooLargeError(
            "Decoded frame exceeds pixel limit"
        )

    return frame
