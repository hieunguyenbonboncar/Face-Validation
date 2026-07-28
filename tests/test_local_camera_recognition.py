from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

import face_validation.local_camera_recognition as local_camera_module
from face_validation.local_camera_recognition import LocalCameraRecognitionService
from face_validation.recognize.tracker import TrackedFace
from face_validation.types import BBox, Frame


class FakeSource:
    def __init__(
        self,
        frames: list[Frame] | None = None,
        *,
        open_error: Exception | None = None,
        fps: float = 25.0,
    ) -> None:
        self._frames = deque(frames or [])
        self._open_error = open_error
        self._fps = fps
        self._closed = threading.Event()
        self.open_count = 0
        self.close_count = 0

    def open(self) -> None:
        self.open_count += 1
        if self._open_error is not None:
            raise self._open_error

    def read(self) -> Frame | None:
        if self._frames:
            return self._frames.popleft()
        self._closed.wait(timeout=2.0)
        return None

    def close(self) -> None:
        self.close_count += 1
        self._closed.set()

    @property
    def width(self) -> int:
        return 200

    @property
    def height(self) -> int:
        return 100

    @property
    def fps(self) -> float:
        return self._fps


class FakeEngine:
    def __init__(
        self,
        tracked_faces: list[TrackedFace] | None = None,
        *,
        process_error: Exception | None = None,
    ) -> None:
        self.tracked_faces = tracked_faces or []
        self.process_error = process_error
        self.reset_count = 0
        self.processed: list[np.ndarray] = []

    def reset(self) -> None:
        self.reset_count += 1

    def process(self, image: np.ndarray) -> list[TrackedFace]:
        self.processed.append(image)
        if self.process_error is not None:
            raise self.process_error
        return self.tracked_faces


class CountingLock:
    def __init__(self) -> None:
        self.enter_count = 0
        self._lock = threading.Lock()

    def __enter__(self):
        self._lock.acquire()
        self.enter_count += 1
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._lock.release()


class BlockingEngine(FakeEngine):
    def __init__(self) -> None:
        super().__init__()
        self.inference_started = threading.Event()
        self.release_inference = threading.Event()

    def process(self, image: np.ndarray) -> list[TrackedFace]:
        self.processed.append(image)
        self.inference_started.set()
        self.release_inference.wait(timeout=2.0)
        return []


class FpsErrorSource(FakeSource):
    @property
    def fps(self) -> float:
        raise RuntimeError("fps unavailable")


class FlakyCloseSource(FakeSource):
    def close(self) -> None:
        self.close_count += 1
        if self.close_count == 1:
            raise RuntimeError("temporary close failure")
        self._closed.set()


class StubbornSource(FakeSource):
    def __init__(self) -> None:
        super().__init__()
        self.read_started = threading.Event()
        self.release_read = threading.Event()

    def read(self) -> Frame | None:
        self.read_started.set()
        self.release_read.wait(timeout=2.0)
        return None

    def close(self) -> None:
        self.close_count += 1


class ContinuousSource(FakeSource):
    def __init__(self) -> None:
        super().__init__()
        self._index = 0

    def read(self) -> Frame | None:
        if self._closed.is_set():
            return None
        time.sleep(0.005)
        frame = make_frame(self._index, time.monotonic())
        self._index += 1
        return frame


def make_frame(index: int = 0, timestamp: float = 1.0) -> Frame:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:, :100] = (255, 0, 0)
    image[:, 100:] = (0, 0, 255)
    return Frame(image=image, index=index, timestamp=timestamp)


def make_tracked_face() -> TrackedFace:
    return TrackedFace(
        track_id=7,
        bbox=BBox(20, 20, 60, 60),
        landmarks=np.zeros((5, 2), dtype=np.float32),
        det_score=0.98,
        subject_id="passenger-1",
        score=0.93,
        attempted=True,
    )


def face_handler(tracked_faces, mode, width, height):
    assert mode in {"checkin", "checkout"}
    return [
        {
            "trackId": face.track_id,
            "recognized": face.subject_id is not None,
            "subjectId": face.subject_id,
            "name": "Student One",
            "score": face.score,
            "bbox": {
                "x": face.bbox.x1 / width,
                "y": face.bbox.y1 / height,
                "w": face.bbox.width / width,
                "h": face.bbox.height / height,
            },
        }
        for face in tracked_faces
    ]


def wait_for(service, predicate, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = service.status()
        if predicate(status):
            return status
        time.sleep(0.01)
    raise AssertionError(f"service state did not converge: {service.status()}")


def test_start_processes_frames_and_renders_without_second_mirror():
    source = FakeSource([make_frame()])
    engine = FakeEngine([make_tracked_face()])
    handler_calls = []

    def handler(tracked_faces, mode, width, height):
        handler_calls.append((tracked_faces, mode, width, height))
        return face_handler(tracked_faces, mode, width, height)

    service = LocalCameraRecognitionService(lambda: source, engine, handler)
    try:
        started = service.start("checkin")
        assert started["running"] is True
        status = wait_for(service, lambda value: value["sequence"] == 1)

        assert engine.reset_count == 1
        assert handler_calls[0][1:] == ("checkin", 200, 100)
        assert status == {
            "running": True,
            "mode": "checkin",
            "error": None,
            "faces": face_handler([make_tracked_face()], "checkin", 200, 100),
            "frame": {"width": 200, "height": 100, "index": 0, "timestamp": 1.0},
            "fps": 25.0,
            "sequence": 1,
            "events": [],
        }

        jpeg = service.latest_jpeg()
        assert jpeg is not None
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded[80, 25, 0] > decoded[80, 25, 2]
        assert decoded[80, 175, 2] > decoded[80, 175, 0]
        assert decoded[20, 40, 1] > decoded[20, 40, 0]
    finally:
        service.close()

    assert source.close_count == 1


def test_mjpeg_stream_frames_latest_jpeg_and_ends_after_stop():
    source = FakeSource([make_frame()])
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine([make_tracked_face()]),
        face_handler,
    )
    service.start("checkout")
    wait_for(service, lambda value: value["sequence"] == 1)

    stream = service.mjpeg_stream()
    chunk = next(stream)
    jpeg = service.latest_jpeg()
    assert jpeg is not None
    assert chunk.startswith(b"--frame\r\nContent-Type: image/jpeg\r\n")
    assert f"Content-Length: {len(jpeg)}\r\n".encode() in chunk
    assert jpeg in chunk

    repeated_at = time.monotonic()
    repeated = next(stream)
    assert time.monotonic() - repeated_at >= 0.4
    assert repeated == chunk

    stopped = service.stop()
    assert stopped["running"] is False
    assert stopped["mode"] is None
    with pytest.raises(StopIteration):
        next(stream)
    assert source.close_count == 1


def test_shared_engine_lock_wraps_reset_and_process():
    source = FakeSource([make_frame()])
    engine = FakeEngine()
    engine_lock = CountingLock()
    service = LocalCameraRecognitionService(
        lambda: source,
        engine,
        face_handler,
        engine_lock=engine_lock,
    )
    try:
        service.start("checkin")
        wait_for(service, lambda value: value["sequence"] == 1)
        assert engine_lock.enter_count == 2
    finally:
        service.close()


def test_stop_after_inference_skips_result_handler():
    source = FakeSource([make_frame()])
    engine = BlockingEngine()
    handler_called = threading.Event()
    service = LocalCameraRecognitionService(
        lambda: source,
        engine,
        lambda *_: handler_called.set() or [],
    )
    service.start("checkin")
    assert engine.inference_started.wait(timeout=1.0)

    stop_thread = threading.Thread(target=service.stop)
    stop_thread.start()
    wait_for_close = time.monotonic() + 1.0
    while source.close_count == 0 and time.monotonic() < wait_for_close:
        time.sleep(0.005)
    engine.release_inference.set()
    stop_thread.join(timeout=1.0)

    assert not stop_thread.is_alive()
    assert handler_called.is_set() is False
    assert source.close_count == 1


def test_fps_failure_still_releases_source():
    source = FpsErrorSource()
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        face_handler,
    )
    service.start("checkin")
    status = wait_for(service, lambda value: not value["running"])

    assert status["error"] == "fps unavailable"
    assert source.close_count == 1


def test_stop_join_is_bounded_and_blocks_restart_while_worker_lives(monkeypatch):
    monkeypatch.setattr(local_camera_module, "_WORKER_JOIN_TIMEOUT_SECONDS", 0.05)
    stubborn = StubbornSource()
    recovered = FakeSource()
    sources = iter([stubborn, recovered])
    service = LocalCameraRecognitionService(
        lambda: next(sources),
        FakeEngine(),
        face_handler,
    )
    service.start("checkin")
    assert stubborn.read_started.wait(timeout=1.0)

    started_at = time.monotonic()
    status = service.stop()
    elapsed = time.monotonic() - started_at
    assert elapsed < 0.5
    assert status["running"] is False
    assert "did not stop" in status["error"]
    with pytest.raises(RuntimeError, match="still stopping"):
        service.start("checkin")

    stubborn.release_read.set()
    deadline = time.monotonic() + 1.0
    while True:
        try:
            restarted = service.start("checkin")
            break
        except RuntimeError as exc:
            assert "still stopping" in str(exc)
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)
    assert restarted["running"] is True
    service.close()


def test_close_retries_failure_without_concurrent_double_close():
    source = FlakyCloseSource()
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        face_handler,
    )
    service.start("checkout")
    service.close()

    assert source.close_count == 2
    assert service.status()["running"] is False


def test_lease_timeout_stops_abandoned_camera():
    source = ContinuousSource()
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        face_handler,
        lease_timeout=0.05,
    )
    service.start("checkin")
    status = wait_for(
        service,
        lambda value: not value["running"] and value["error"] is not None,
    )

    assert status["error"] == "camera lease expired"
    assert source.close_count == 1


def test_heartbeat_renews_camera_lease():
    source = ContinuousSource()
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        face_handler,
        lease_timeout=0.05,
    )
    try:
        service.start("checkin")
        for _ in range(6):
            time.sleep(0.02)
            assert service.heartbeat()["running"] is True
        assert service.status()["error"] is None
    finally:
        service.close()


def test_status_retains_only_bounded_just_marked_events():
    source = FakeSource([make_frame(index, float(index)) for index in range(4)])
    handled = 0

    def event_handler(*_args):
        nonlocal handled
        event_id = f"evt-{handled}"
        face = {
            "subjectId": "passenger-1",
            "name": "Student One",
            "status": "check_in",
            "score": 0.91,
            "justMarked": True,
            "bbox": {"x": 0.1, "y": 0.2, "w": 0.2, "h": 0.4},
        }
        if handled % 2:
            face["eventId"] = event_id
        else:
            face["event"] = {"eventId": event_id, "occurredAt": f"t-{handled}"}
        handled += 1
        return [face]

    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        event_handler,
        event_limit=2,
    )
    try:
        service.start("checkin")
        status = wait_for(service, lambda value: value["sequence"] == 4)
        assert [event["eventId"] for event in status["events"]] == [
            "evt-2",
            "evt-3",
        ]
        assert status["events"][-1]["mode"] == "checkin"
        assert status["events"][-1]["subjectId"] == "passenger-1"
        assert status["events"][-1]["score"] == 0.91
    finally:
        service.close()


def test_overlay_label_transliterates_vietnamese_for_opencv_font():
    label = LocalCameraRecognitionService._face_label(
        {"name": "Đặng Ánh", "score": 0.91}
    )

    assert label == "Dang Anh 0.91"


def test_camera_open_failure_releases_source_and_can_retry():
    failed = FakeSource(open_error=RuntimeError("camera permission denied"))
    recovered = FakeSource([make_frame()])
    sources = iter([failed, recovered])
    engine = FakeEngine()
    service = LocalCameraRecognitionService(lambda: next(sources), engine, face_handler)
    try:
        status = service.start("checkin")
        assert status["running"] is False
        assert status["mode"] is None
        assert status["error"] == "camera permission denied"
        assert failed.close_count == 1
        assert engine.reset_count == 0

        retry = service.start("checkin")
        assert retry["running"] is True
        wait_for(service, lambda value: value["sequence"] == 1)
        assert engine.reset_count == 1
        assert service.status()["error"] is None
    finally:
        service.close()

    assert recovered.close_count == 1


def test_concurrent_start_uses_one_source_and_resets_engine_once():
    source = FakeSource()
    engine = FakeEngine()
    factory_count = 0
    factory_lock = threading.Lock()

    def factory():
        nonlocal factory_count
        with factory_lock:
            factory_count += 1
        return source

    service = LocalCameraRecognitionService(factory, engine, face_handler)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(lambda _: service.start("checkin"), range(6)))
        assert all(status["running"] for status in statuses)
        assert factory_count == 1
        assert source.open_count == 1
        assert engine.reset_count == 1
    finally:
        service.close()


def test_worker_error_is_published_and_source_is_released():
    source = FakeSource([make_frame()])
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(process_error=RuntimeError("model failed")),
        face_handler,
    )
    service.start("checkin")
    status = wait_for(service, lambda value: not value["running"])

    assert status["error"] == "model failed"
    assert status["mode"] is None
    assert status["sequence"] == 0
    assert source.close_count == 1
    service.stop()
    assert source.close_count == 1


def test_close_stops_service_idempotently_and_prevents_restart():
    source = FakeSource()
    service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        face_handler,
    )
    service.start("checkout")
    service.close()
    service.close()

    assert service.status()["running"] is False
    assert source.close_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        service.start("checkout")


def test_mode_and_result_handler_contract_are_enforced():
    service = LocalCameraRecognitionService(
        lambda: FakeSource(),
        FakeEngine(),
        face_handler,
    )
    with pytest.raises(ValueError, match="mode"):
        service.start("invalid")

    source = FakeSource([make_frame()])
    invalid_service = LocalCameraRecognitionService(
        lambda: source,
        FakeEngine(),
        lambda *_: {"faces": []},
    )
    invalid_service.start("checkin")
    status = wait_for(invalid_service, lambda value: not value["running"])
    assert status["error"] == "result_handler must return a list of dictionaries"
    assert source.close_count == 1
