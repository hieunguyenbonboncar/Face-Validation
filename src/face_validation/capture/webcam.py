"""Live webcam source (OpenCV / V4L2 / DirectShow)."""

from __future__ import annotations

import time

import cv2

from face_validation.capture.base import FrameSource
from face_validation.config import CaptureConfig
from face_validation.types import Frame


class WebcamSource(FrameSource):
    def __init__(self, cfg: CaptureConfig) -> None:
        self._cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._index = 0
        self._width = 0
        self._height = 0
        self._fps = 0.0

    def open(self) -> None:
        # CAP_DSHOW avoids the multi-second MSMF startup stall on Windows.
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self._cfg.webcam_index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self._cfg.webcam_index, cv2.CAP_ANY)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open webcam index {self._cfg.webcam_index}")

        # MJPG must be set before the resolution: many UVC cameras silently cap
        # themselves at a low FPS when left in raw YUY2 at 720p or above.
        if self._cfg.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self._cfg.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)
        # A deep driver buffer turns into visible latency: we would be scoring
        # frames from half a second ago and telling the passenger to hold still.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(self._cfg.fps)
        self._index = 0

    def read(self) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("WebcamSource.read() before open()")
        ok, image = self._cap.read()
        if not ok or image is None:
            return None
        if self._cfg.mirror:
            # Mirror before detection so landmark coordinates match what is drawn.
            image = cv2.flip(image, 1)
        frame = Frame(image=image, index=self._index, timestamp=time.monotonic())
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
