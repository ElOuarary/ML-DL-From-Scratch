from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

from .types import Image


class CameraSource:
    """Adapter over a webcam cv2.VideoCapture."""

    def __init__(self, index: int = 0) -> None:
        self._capture = cv2.VideoCapture(index)
        if not self._capture.isOpened():
            raise RuntimeError(f"could not open camera {index}")

    def read(self) -> Image | None:
        """Read one camera frame."""
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        return cast(Image, np.asarray(frame))

    def release(self) -> None:
        """Release the camera."""
        self._capture.release()


class VideoFileSource:
    """Adapter over a video file cv2.VideoCapture."""

    def __init__(self, path: str | Path) -> None:
        video_path = Path(path)
        if not video_path.is_file():
            raise FileNotFoundError(f"video file not found: {video_path}")
        self._capture = cv2.VideoCapture(str(video_path))
        if not self._capture.isOpened():
            raise RuntimeError(f"could not open video: {video_path}")

    def read(self) -> Image | None:
        """Read one video frame."""
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        return cast(Image, np.asarray(frame))

    def release(self) -> None:
        """Release the video capture."""
        self._capture.release()


class WindowSink:
    """Strategy: display frames in an OpenCV window."""

    def __init__(self, window_name: str = "ar_app") -> None:
        self._window_name = window_name

    def write(self, frame: Image, index: int) -> None:
        """Show one frame."""
        cv2.imshow(self._window_name, frame)
        cv2.waitKey(1)

    def close(self) -> None:
        """Close all OpenCV windows."""
        cv2.destroyAllWindows()


class ImageDirSink:
    """Strategy: write frames as numbered PNG files."""

    def __init__(self, directory: str | Path) -> None:
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)

    def write(self, frame: Image, index: int) -> None:
        """Write one frame to ``frame_XXXX.png``."""
        path = self._directory / f"frame_{index:04d}.png"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"could not write {path}")

    def close(self) -> None:
        """Nothing to release."""


class VideoFileSink:
    """Strategy: write frames to an MP4 file."""

    def __init__(
        self, path: str | Path, fps: float = 30.0, size: tuple[int, int] = (640, 480)
    ) -> None:
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"could not open video writer: {path}")

    def write(self, frame: Image, index: int) -> None:
        """Append one frame."""
        self._writer.write(frame)

    def close(self) -> None:
        """Release the writer."""
        self._writer.release()
