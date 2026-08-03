"""Thread-safe local camera recognition and MJPEG publishing."""

from __future__ import annotations

import copy
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from typing import Any

import cv2
import numpy as np

from face_validation.capture.base import FrameSource
from face_validation.recognize.engine import RecognitionEngine
from face_validation.recognize.tracker import TrackedFace

SourceFactory = Callable[[], FrameSource]
ResultHandler = Callable[[Sequence[TrackedFace], str, int, int], list[dict[str, Any]]]

_MJPEG_BOUNDARY = b"frame"
_VALID_MODES = frozenset({"checkin", "checkout"})
_GREEN = (74, 163, 22)
_RED = (38, 38, 220)
_LABEL_TEXT = (255, 255, 255)
_WORKER_JOIN_TIMEOUT_SECONDS = 2.0
_MJPEG_RETRY_SECONDS = 0.5
_SOURCE_CLOSE_ATTEMPTS = 2
_DEFAULT_LEASE_TIMEOUT_SECONDS = 10.0
_DEFAULT_EVENT_LIMIT = 50


class LocalCameraRecognitionService:
    """Own one local frame source, recognition loop, and rendered JPEG stream.

    The source is expected to mirror frames when configured to do so. Recognition
    and overlay rendering both use that same image, so no second horizontal
    transform is applied here.
    """

    def __init__(
        self,
        source_factory: SourceFactory,
        engine: RecognitionEngine,
        result_handler: ResultHandler,
        *,
        engine_lock: AbstractContextManager[Any] | None = None,
        lease_timeout: float | None = _DEFAULT_LEASE_TIMEOUT_SECONDS,
        event_limit: int = _DEFAULT_EVENT_LIMIT,
    ) -> None:
        if lease_timeout is not None and lease_timeout <= 0.0:
            raise ValueError("lease_timeout must be positive or None")
        if event_limit < 1:
            raise ValueError("event_limit must be at least 1")

        self._source_factory = source_factory
        self._engine = engine
        self._result_handler = result_handler
        self._engine_lock = engine_lock or threading.Lock()
        self._lease_timeout = lease_timeout

        self._lifecycle_lock = threading.Lock()
        self._condition = threading.Condition()
        self._stop_event = threading.Event()

        self._source: FrameSource | None = None
        self._source_released = True
        self._source_closing = False
        self._worker: threading.Thread | None = None
        self._closed = False

        self._running = False
        self._mode: str | None = None
        self._error: str | None = None
        self._faces: list[dict[str, Any]] = []
        self._frame: dict[str, Any] | None = None
        self._fps = 0.0
        self._sequence = 0
        self._latest_jpeg: bytes | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=event_limit)
        self._lease_deadline: float | None = None

    def start(self, mode: str) -> dict[str, Any]:
        """Open the camera and start recognition.

        Camera and engine startup failures are represented in the returned
        status so an API adapter can relay a recoverable local-camera error.
        """
        if mode not in _VALID_MODES:
            raise ValueError("mode must be 'checkin' or 'checkout'")

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("local camera recognition service is closed")

            with self._condition:
                if self._running:
                    if self._mode != mode:
                        raise RuntimeError(
                            f"camera is already running in {self._mode!r} mode"
                        )
                    return self._status_locked()
                if self._worker is not None and self._worker.is_alive():
                    raise RuntimeError("previous camera worker is still stopping")
                stale_source = (
                    self._source
                    if self._source is not None and not self._source_released
                    else None
                )

            if stale_source is not None and not self._release_source(stale_source):
                return self.status()

            with self._condition:
                if self._source is stale_source:
                    self._source = None
                self._clear_session_locked()

            source: FrameSource | None = None
            try:
                source = self._source_factory()
                source.open()
                with self._engine_lock:
                    self._engine.reset()
            except Exception as exc:
                if source is not None:
                    self._close_startup_source(source)
                self._record_start_error(exc)
                return self.status()

            self._stop_event.clear()
            worker = threading.Thread(
                target=self._run,
                args=(source, mode),
                name="local-camera-recognition",
                daemon=True,
            )
            with self._condition:
                self._source = source
                self._source_released = False
                self._source_closing = False
                self._worker = worker
                self._running = True
                self._mode = mode
                self._renew_lease_locked()
                self._condition.notify_all()

            try:
                worker.start()
            except Exception as exc:
                self._stop_event.set()
                released = self._release_source(source)
                with self._condition:
                    if released and self._source is source:
                        self._source = None
                    self._worker = None
                    self._running = False
                    self._mode = None
                    self._lease_deadline = None
                    self._error = self._error_message(exc)
                    self._condition.notify_all()

            return self.status()

    def stop(self) -> dict[str, Any]:
        """Stop recognition and release the current source. Safe to repeat."""
        with self._lifecycle_lock:
            self._stop_locked()
            return self.status()

    def close(self) -> None:
        """Permanently stop the service and release its source."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self._stop_locked()
            self._closed = True

    def status(self) -> dict[str, Any]:
        """Return a detached snapshot suitable for a JSON API response."""
        with self._condition:
            return self._status_locked()

    def heartbeat(self) -> dict[str, Any]:
        """Renew the UI lease while recognition is running."""
        with self._condition:
            if self._running:
                self._renew_lease_locked()
            return self._status_locked()

    def latest_jpeg(self) -> bytes | None:
        """Return the latest rendered JPEG, or ``None`` before the first frame."""
        with self._condition:
            return self._latest_jpeg

    def mjpeg_stream(self) -> Iterator[bytes]:
        """Yield new frames and periodically repeat the latest MJPEG frame."""
        last_sequence = -1
        while True:
            with self._condition:
                changed = self._condition.wait_for(
                    lambda last_sequence=last_sequence: (
                        self._latest_jpeg is not None
                        and self._sequence != last_sequence
                    )
                    or not self._running,
                    timeout=_MJPEG_RETRY_SECONDS,
                )
                if (
                    self._latest_jpeg is not None
                    and self._sequence != last_sequence
                ):
                    jpeg = self._latest_jpeg
                    last_sequence = self._sequence
                elif not self._running:
                    return
                elif not changed and self._latest_jpeg is not None:
                    jpeg = self._latest_jpeg
                else:
                    continue

            yield (
                b"--"
                + _MJPEG_BOUNDARY
                + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode("ascii")
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )

    def _run(self, source: FrameSource, mode: str) -> None:
        previous_timestamp: float | None = None
        fps = 0.0
        error: str | None = None

        try:
            fps = max(0.0, float(source.fps))
            while not self._stop_event.is_set():
                if self._lease_expired():
                    error = "camera lease expired"
                    self._stop_event.set()
                    break

                frame = source.read()
                if self._lease_expired():
                    error = "camera lease expired"
                    self._stop_event.set()
                    break
                if frame is None:
                    if not self._stop_event.is_set():
                        error = "camera stream ended"
                    break

                with self._engine_lock:
                    tracked_faces = self._engine.process(frame.image)
                if self._stop_event.is_set():
                    break
                if self._lease_expired():
                    error = "camera lease expired"
                    self._stop_event.set()
                    break

                faces = self._result_handler(
                    tracked_faces,
                    mode,
                    frame.width,
                    frame.height,
                )
                if not isinstance(faces, list) or not all(
                    isinstance(face, dict) for face in faces
                ):
                    raise TypeError("result_handler must return a list of dictionaries")
                if self._stop_event.is_set():
                    break

                rendered = self._render_frame(frame.image, faces)
                ok, encoded = cv2.imencode(
                    ".jpg",
                    rendered,
                    [cv2.IMWRITE_JPEG_QUALITY, 60],
                )
                if not ok:
                    raise RuntimeError("could not encode local camera frame as JPEG")

                fps = self._updated_fps(fps, previous_timestamp, frame.timestamp)
                previous_timestamp = frame.timestamp
                with self._condition:
                    if self._stop_event.is_set():
                        break
                    self._faces = copy.deepcopy(faces)
                    self._frame = {
                        "width": frame.width,
                        "height": frame.height,
                        "index": frame.index,
                        "timestamp": frame.timestamp,
                    }
                    self._fps = fps
                    self._sequence += 1
                    self._latest_jpeg = encoded.tobytes()
                    self._retain_events_locked(faces, mode)
                    self._condition.notify_all()
        except Exception as exc:
            error = self._error_message(exc)
        finally:
            released = self._release_source(source)
            with self._condition:
                if released and self._source is source:
                    self._source = None
                if self._worker is threading.current_thread():
                    self._worker = None
                self._running = False
                self._mode = None
                self._lease_deadline = None
                if error is not None:
                    self._error = error
                self._condition.notify_all()

    def _stop_locked(self) -> None:
        with self._condition:
            source = self._source
            worker = self._worker
            self._stop_event.set()
            self._lease_deadline = None

        if source is not None:
            self._release_source(source)
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=_WORKER_JOIN_TIMEOUT_SECONDS)

        with self._condition:
            worker_alive = worker is not None and worker.is_alive()
            self._running = False
            self._mode = None
            if worker_alive and self._error is None:
                self._error = (
                    "camera worker did not stop within "
                    f"{_WORKER_JOIN_TIMEOUT_SECONDS:.1f} seconds"
                )
            if not worker_alive and self._worker is worker:
                self._worker = None
            if (
                not worker_alive
                and self._source is source
                and self._source_released
            ):
                self._source = None
            self._condition.notify_all()

    def _release_source(self, source: FrameSource) -> bool:
        with self._condition:
            while (
                self._source is source
                and self._source_closing
                and not self._source_released
            ):
                self._condition.wait()
            if self._source is not source:
                return True
            if self._source_released:
                return True
            self._source_closing = True

        close_error: Exception | None = None
        released = False
        for _attempt in range(_SOURCE_CLOSE_ATTEMPTS):
            try:
                source.close()
                released = True
                break
            except Exception as exc:
                close_error = exc

        with self._condition:
            self._source_closing = False
            self._source_released = released
            if close_error is not None and not released:
                if self._error is None:
                    self._error = self._error_message(close_error)
            self._condition.notify_all()
        return released

    @staticmethod
    def _close_startup_source(source: FrameSource) -> None:
        for _attempt in range(_SOURCE_CLOSE_ATTEMPTS):
            try:
                source.close()
                return
            except Exception:
                continue

    def _record_start_error(self, exc: Exception) -> None:
        with self._condition:
            self._running = False
            self._mode = None
            self._error = self._error_message(exc)
            self._condition.notify_all()

    def _clear_session_locked(self) -> None:
        self._running = False
        self._mode = None
        self._error = None
        self._faces = []
        self._frame = None
        self._fps = 0.0
        self._latest_jpeg = None
        self._events.clear()
        self._lease_deadline = None

    def _status_locked(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "mode": self._mode,
            "error": self._error,
            "faces": copy.deepcopy(self._faces),
            "frame": copy.deepcopy(self._frame),
            "fps": self._fps,
            "sequence": self._sequence,
            "events": copy.deepcopy(list(self._events)),
        }

    def _renew_lease_locked(self) -> None:
        if self._lease_timeout is not None:
            self._lease_deadline = time.monotonic() + self._lease_timeout

    def _lease_expired(self) -> bool:
        with self._condition:
            return (
                self._lease_deadline is not None
                and time.monotonic() >= self._lease_deadline
            )

    def _retain_events_locked(
        self,
        faces: Sequence[dict[str, Any]],
        mode: str,
    ) -> None:
        retained_ids = {event["eventId"] for event in self._events}
        for face in faces:
            event = self._event_from_face(face, mode)
            if event is None or event["eventId"] in retained_ids:
                continue
            self._events.append(event)
            retained_ids.add(event["eventId"])

    @staticmethod
    def _event_from_face(
        face: dict[str, Any],
        mode: str,
    ) -> dict[str, Any] | None:
        if not face.get("justMarked"):
            return None

        raw_event = face.get("event")
        event = copy.deepcopy(raw_event) if isinstance(raw_event, dict) else {}
        event_id = face.get("eventId") or event.get("eventId") or event.get("id")
        if event_id is None:
            return None

        event["eventId"] = str(event_id)
        event.setdefault("subjectId", face.get("subjectId"))
        event.setdefault("name", face.get("name"))
        event.setdefault("status", face.get("status"))
        event.setdefault("score", face.get("score"))
        event.setdefault("mode", mode)
        return event

    @staticmethod
    def _error_message(exc: Exception) -> str:
        message = str(exc).strip()
        return message or type(exc).__name__

    @staticmethod
    def _updated_fps(
        current: float,
        previous_timestamp: float | None,
        timestamp: float,
    ) -> float:
        if previous_timestamp is None or timestamp <= previous_timestamp:
            return current
        instantaneous = 1.0 / (timestamp - previous_timestamp)
        return instantaneous if current <= 0.0 else (0.8 * current + 0.2 * instantaneous)

    @staticmethod
    def _render_frame(
        image: np.ndarray,
        faces: Sequence[dict[str, Any]],
    ) -> np.ndarray:
        canvas = image.copy()
        height, width = canvas.shape[:2]

        for face in faces:
            box = face.get("bbox")
            if not isinstance(box, dict):
                continue
            try:
                x = float(box["x"])
                y = float(box["y"])
                box_width = float(box["w"])
                box_height = float(box["h"])
            except (KeyError, TypeError, ValueError):
                continue
            if box_width <= 0.0 or box_height <= 0.0:
                continue

            x1 = int(round(max(0.0, min(1.0, x)) * width))
            y1 = int(round(max(0.0, min(1.0, y)) * height))
            x2 = int(round(max(0.0, min(1.0, x + box_width)) * width))
            y2 = int(round(max(0.0, min(1.0, y + box_height)) * height))
            if x2 <= x1 or y2 <= y1:
                continue

            recognized = bool(face.get("recognized"))
            color = _GREEN if recognized else _RED
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            label = LocalCameraRecognitionService._face_label(face)
            if not label:
                continue
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                font,
                0.5,
                1,
            )
            label_top = max(0, y1 - text_height - baseline - 8)
            label_bottom = min(height, label_top + text_height + baseline + 8)
            label_right = min(width, x1 + text_width + 10)
            cv2.rectangle(
                canvas,
                (x1, label_top),
                (label_right, label_bottom),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 5, label_bottom - baseline - 4),
                font,
                0.5,
                _LABEL_TEXT,
                1,
                cv2.LINE_AA,
            )

        return canvas

    @staticmethod
    def _face_label(face: dict[str, Any]) -> str:
        raw_name = str(face.get("name") or face.get("subjectId") or "").strip()
        name = (
            unicodedata.normalize(
                "NFKD", raw_name.replace("Đ", "D").replace("đ", "d")
            )
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        score = face.get("score")
        if not name:
            return ""
        if isinstance(score, (int, float)):
            return f"{name} {float(score):.2f}"
        return name
