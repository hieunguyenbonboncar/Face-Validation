"""Tests for synchronous video-level enrollment validation."""

from __future__ import annotations

import cv2
import numpy as np

from face_validation.capture.base import FrameSource
from face_validation.config import load_config
from face_validation.enroll.buckets import BucketSet
from face_validation.pipeline import FrameResult
from face_validation.pose.estimator import PoseAngles
from face_validation.quality.evaluator import QualityReport
from face_validation.quality.metrics import FaceMetrics
from face_validation.quality.scorer import QualityScore
from face_validation.types import BBox, Face, Frame
from face_validation.video_validation import (
    FaceVideoValidationService,
    VideoMetadata,
    VideoValidationSettings,
)


class FakeSource(FrameSource):
    def __init__(
        self,
        frames: list[Frame],
        *,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
    ):
        self._frames = frames
        self._width = width
        self._height = height
        self._fps = fps
        self._pos = 0

    def open(self) -> None:
        self._pos = 0

    def read(self) -> Frame | None:
        if self._pos >= len(self._frames):
            return None
        frame = self._frames[self._pos]
        self._pos += 1
        return frame

    def close(self) -> None:
        pass

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps


class FakeProcessor:
    def __init__(self, results: list[FrameResult], bucket_set: BucketSet):
        self._results = results
        self._pos = 0
        self.buckets = bucket_set

    def process(self, frame: Frame) -> FrameResult:
        result = self._results[self._pos]
        self._pos += 1
        return result


def make_frame(index: int, timestamp: float) -> Frame:
    return Frame(image=np.zeros((720, 1280, 3), dtype=np.uint8), index=index, timestamp=timestamp)


def make_result(
    frame: Frame,
    bucket: str,
    *,
    accepted: bool = True,
    score: float = 0.9,
    yaw: float = 0.0,
    pitch: float = 0.0,
    nose_offset_ratio: float = 0.0,
) -> FrameResult:
    bbox = BBox(500, 220, 780, 500)
    iod = 160.0
    nose_x = 640.0 + nose_offset_ratio * iod
    landmarks = np.array(
        [[560, 320], [720, 320], [nose_x, 370], [580, 430], [700, 430]], dtype=np.float32
    )
    face = Face(bbox=bbox, landmarks=landmarks, det_score=0.95)
    metrics = FaceMetrics(
        det_score=0.95,
        face_count=1,
        face_size_ratio=0.3,
        edge_margin_ratio=0.1,
        centering=0.05,
        roll_deg=0.0,
        motion=0.0,
        sharpness=160.0,
        brightness=128.0,
        contrast=48.0,
    )
    report = QualityReport(
        metrics=metrics,
        gates=[],
        passed=accepted,
        score=QualityScore(total=score) if accepted else None,
    )
    return FrameResult(
        frame=frame,
        faces=[face],
        primary=face,
        report=report,
        pose=PoseAngles(yaw=yaw, pitch=pitch, roll=0.0),
        bucket=bucket,
    )


def metadata() -> VideoMetadata:
    return VideoMetadata(width=1280, height=720, fps=30.0, frame_count=300, duration_seconds=10.0)


def service(tmp_path) -> FaceVideoValidationService:
    cfg = load_config()
    pose_capture = cfg.video_validation.pose_capture
    settings = VideoValidationSettings(
        output_dir=tmp_path,
        side_min_abs_yaw_deg=pose_capture.side_min_abs_yaw_deg,
        side_min_nose_offset_ratio=pose_capture.side_min_nose_offset_ratio,
        vertical_min_abs_pitch_deg=pose_capture.vertical_min_abs_pitch_deg,
    )
    return FaceVideoValidationService(cfg, settings)


def bucket_center(bucket_set: BucketSet, name: str) -> tuple[float, float]:
    bucket = bucket_set.get(name)
    return bucket.yaw_center, bucket.pitch_center


def test_video_passes_with_required_pose_coverage(tmp_path):
    cfg = load_config()
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    left_yaw, left_pitch = bucket_center(bucket_set, "LEFT")
    right_yaw, right_pitch = bucket_center(bucket_set, "RIGHT")
    frames = [make_frame(i * 10, float(i)) for i in range(3)]
    results = [
        make_result(frames[0], "FRONTAL"),
        make_result(frames[1], "LEFT", yaw=left_yaw, pitch=left_pitch, nose_offset_ratio=-0.12),
        make_result(frames[2], "RIGHT", yaw=right_yaw, pitch=right_pitch, nose_offset_ratio=0.12),
    ]
    processor = FakeProcessor(results, bucket_set)

    result = service(tmp_path).validate_stream(
        FakeSource(frames),
        metadata(),
        processor=processor,
        request_id="test_pass",
    )

    assert result.passed is True
    assert {f.angle for f in result.selected_frames} == {"front", "left", "right"}
    aligned = cv2.imread(result.selected_frames[0].aligned_image_path)
    assert aligned is not None
    assert aligned.shape == (112, 112, 3)
    assert result.angle_coverage is not None
    assert result.angle_coverage.missing == []


def test_video_fails_when_required_side_angle_is_missing(tmp_path):
    cfg = load_config()
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    left_yaw, left_pitch = bucket_center(bucket_set, "LEFT")
    frames = [make_frame(i * 10, float(i)) for i in range(2)]
    results = [
        make_result(frames[0], "FRONTAL"),
        make_result(frames[1], "LEFT", yaw=left_yaw, pitch=left_pitch, nose_offset_ratio=-0.12),
    ]
    processor = FakeProcessor(results, bucket_set)

    result = service(tmp_path).validate_stream(
        FakeSource(frames),
        metadata(),
        processor=processor,
        request_id="test_missing_right",
    )

    assert result.passed is False
    assert any(error.code == "MISSING_RIGHT_FACE_ANGLE" for error in result.errors)


def test_side_pose_must_be_deep_inside_bucket_to_be_selected(tmp_path):
    cfg = load_config()
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    left = bucket_set.get("LEFT")
    right_yaw, right_pitch = bucket_center(bucket_set, "RIGHT")
    frames = [make_frame(i * 10, float(i)) for i in range(3)]
    shallow_left_yaw = left.yaw_max
    results = [
        make_result(frames[0], "FRONTAL"),
        make_result(frames[1], "LEFT", yaw=shallow_left_yaw, pitch=left.pitch_center),
        make_result(frames[2], "RIGHT", yaw=right_yaw, pitch=right_pitch, nose_offset_ratio=0.12),
    ]
    processor = FakeProcessor(results, bucket_set)

    result = service(tmp_path).validate_stream(
        FakeSource(frames),
        metadata(),
        processor=processor,
        request_id="test_shallow_left",
    )

    assert result.passed is False
    assert {f.angle for f in result.selected_frames} == {"front", "right"}
    assert result.stats["poseFilteredFrames"] == 1
    left_error = next(error for error in result.errors if error.code == "MISSING_LEFT_FACE_ANGLE")
    assert "too close to the frontal pose" in left_error.message


def test_side_pose_with_centered_nose_is_not_selected(tmp_path):
    cfg = load_config()
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    right_yaw, right_pitch = bucket_center(bucket_set, "RIGHT")
    frames = [make_frame(i * 10, float(i)) for i in range(2)]
    results = [
        make_result(frames[0], "FRONTAL"),
        make_result(frames[1], "RIGHT", yaw=right_yaw, pitch=right_pitch),
    ]
    processor = FakeProcessor(results, bucket_set)

    result = service(tmp_path).validate_stream(
        FakeSource(frames),
        metadata(),
        processor=processor,
        request_id="test_centered_nose_right",
    )

    assert {f.angle for f in result.selected_frames} == {"front"}
    assert result.stats["poseFilteredFrames"] == 1


class FakeEmbedder:
    """Deterministic stand-in for the ONNX embedder: a face's embedding depends
    only on its mean color, so identical crops embed identically."""

    model_name = "fake"
    embedding_dim = 8

    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        base = float(aligned_face.mean()) / 255.0
        return np.array([base + i * 0.01 for i in range(8)], dtype=np.float32)


def _passing_stream(cfg, tmp_path, embedder=None, store=None):
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    left_yaw, left_pitch = bucket_center(bucket_set, "LEFT")
    right_yaw, right_pitch = bucket_center(bucket_set, "RIGHT")
    frames = [make_frame(i * 10, float(i)) for i in range(3)]
    results = [
        make_result(frames[0], "FRONTAL"),
        make_result(frames[1], "LEFT", yaw=left_yaw, pitch=left_pitch, nose_offset_ratio=-0.12),
        make_result(frames[2], "RIGHT", yaw=right_yaw, pitch=right_pitch, nose_offset_ratio=0.12),
    ]
    pose_capture = cfg.video_validation.pose_capture
    settings = VideoValidationSettings(
        output_dir=tmp_path,
        side_min_abs_yaw_deg=pose_capture.side_min_abs_yaw_deg,
        side_min_nose_offset_ratio=pose_capture.side_min_nose_offset_ratio,
        vertical_min_abs_pitch_deg=pose_capture.vertical_min_abs_pitch_deg,
    )
    svc = FaceVideoValidationService(cfg, settings, embedder=embedder, store=store)
    return svc.validate_stream(
        FakeSource(frames),
        metadata(),
        processor=FakeProcessor(results, bucket_set),
        request_id="enroll_test",
        subject_id="student_42",
    )


def test_no_embedder_means_no_template(tmp_path):
    cfg = load_config()
    result = _passing_stream(cfg, tmp_path)
    assert result.passed is True
    assert result.enrolled_template is None


def test_embedder_builds_template(tmp_path):
    cfg = load_config()
    result = _passing_stream(cfg, tmp_path, embedder=FakeEmbedder())
    assert result.enrolled_template is not None
    assert result.enrolled_template.embedding_dim == 8
    assert result.enrolled_template.vector_count == len(result.selected_frames)
    assert result.enrolled_template.persisted is False  # no store given
    assert "enrolledTemplate" in result.to_dict()


def test_passing_video_persists_template(tmp_path):
    from face_validation.store import SqliteTemplateStore

    cfg = load_config()
    with SqliteTemplateStore(":memory:") as store:
        result = _passing_stream(cfg, tmp_path, embedder=FakeEmbedder(), store=store)
        assert result.enrolled_template.persisted is True
        assert store.get("student_42") is not None
        samples = store.face_samples("student_42")
        assert len(samples) == result.enrolled_template.vector_count
        assert {sample["pose"] for sample in samples} == {"front", "left", "right"}


def test_failing_video_does_not_persist(tmp_path):
    from face_validation.store import SqliteTemplateStore

    cfg = load_config()
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    # Only FRONTAL -> RIGHT missing -> validation fails.
    frames = [make_frame(0, 0.0)]
    results = [make_result(frames[0], "FRONTAL")]
    settings = VideoValidationSettings(output_dir=tmp_path)
    with SqliteTemplateStore(":memory:") as store:
        svc = FaceVideoValidationService(cfg, settings, embedder=FakeEmbedder(), store=store)
        result = svc.validate_stream(
            FakeSource(frames),
            metadata(),
            processor=FakeProcessor(results, bucket_set),
            request_id="fail_test",
            subject_id="student_99",
        )
        assert result.passed is False
        # Template was built (for reporting) but NOT persisted.
        assert result.enrolled_template is not None
        assert result.enrolled_template.persisted is False
        assert store.get("student_99") is None


def test_metadata_errors_are_reported_with_content_errors(tmp_path):
    cfg = load_config()
    frames = [make_frame(0, 0.0)]
    processor = FakeProcessor(
        [make_result(frames[0], "FRONTAL")],
        BucketSet.from_config(cfg.enroll.buckets),
    )
    short_low_res = VideoMetadata(
        width=320,
        height=240,
        fps=3.0,
        frame_count=3,
        duration_seconds=1.0,
    )

    result = service(tmp_path).validate_stream(
        FakeSource(frames, width=320, height=240, fps=3.0),
        short_low_res,
        processor=processor,
        request_id="test_metadata",
    )

    codes = {error.code for error in result.errors}
    assert {"VIDEO_TOO_SHORT", "RESOLUTION_TOO_LOW", "FPS_TOO_LOW"} <= codes
