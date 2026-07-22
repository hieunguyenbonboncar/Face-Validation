"""Video file source — the reproducible counterpart to the webcam.

Timestamps come from the frame index and the file's FPS rather than a wall
clock, so replaying the same file twice yields identical metrics. Phase 5's
threshold tuning depends on that determinism.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from face_validation.capture.base import FrameSource
from face_validation.types import Frame


class VideoFileSource(FrameSource):
    def __init__(self, path: str | Path, *, loop: bool = False, mirror: bool = False) -> None:
        self._path = Path(path)
        self._loop = loop
        self._mirror = mirror
        self._cap: cv2.VideoCapture | None = None
        self._index = 0
        self._width = 0
        self._height = 0
        self._fps = 0.0

    def open(self) -> None:
        if not self._path.is_file():
            raise FileNotFoundError(f"video file not found: {self._path}")
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"cannot open video file: {self._path}")
        self._cap = cap
        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        # Some containers report 0 or absurd values; fall back rather than
        # producing timestamps that make the motion metric meaningless.
        self._fps = fps if 1.0 <= fps <= 240.0 else 30.0
        self._index = 0

    def read(self) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("VideoFileSource.read() before open()")
        ok, image = self._cap.read()
        if not ok or image is None:
            if self._loop and self._index > 0:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, image = self._cap.read()
                if not ok or image is None:
                    return None
                # Restart the index, and therefore the timestamp, from zero.
                # Letting time run on across the loop point would make the jump
                # from the last frame to the first look like real motion, and
                # the stability gate would reject a perfectly good frame. The
                # backwards timestamp makes StabilityTracker treat it as a new
                # acquisition, which is exactly what it is.
                self._index = 0
            else:
                return None
        if self._mirror:
            image = cv2.flip(image, 1)
        frame = Frame(image=image, index=self._index, timestamp=self._index / self._fps)
        self._index += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps
