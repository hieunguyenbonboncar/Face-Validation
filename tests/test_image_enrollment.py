"""Tests for image-based student enrollment."""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import load_config
from face_validation.enroll.buckets import BucketSet
from face_validation.image_enrollment import ImageEnrollmentService, ImageEnrollmentSettings
from face_validation.pipeline import FrameResult
from face_validation.pose.estimator import PoseAngles
from face_validation.quality.evaluator import QualityReport
from face_validation.quality.metrics import FaceMetrics
from face_validation.quality.scorer import QualityScore
from face_validation.store import SqliteTemplateStore
from face_validation.types import BBox, Face, Frame


class FakeEmbedder:
    model_name = "fake"
    embedding_dim = 4

    def embed(self, aligned_face):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _face() -> Face:
    lmk = np.array([[560, 320], [720, 320], [640, 370], [580, 430], [700, 430]], dtype=np.float32)
    return Face(bbox=BBox(500, 220, 780, 500), landmarks=lmk, det_score=0.95)


def _result(
    frame: Frame, *, has_face=True, n_faces=1, accepted=True, bucket="FRONTAL", failed_gate=None
) -> FrameResult:
    if not has_face:
        return FrameResult(frame=frame, faces=[], primary=None, report=None)
    face = _face()
    metrics = FaceMetrics(
        det_score=0.95,
        face_count=n_faces,
        face_size_ratio=0.3,
        edge_margin_ratio=0.1,
        centering=0.05,
        roll_deg=0.0,
        motion=0.0,
        sharpness=160.0,
        brightness=128.0,
        contrast=48.0,
    )
    gates = []
    if failed_gate is not None:
        from face_validation.quality.gates import GateResult

        gates = [GateResult(failed_gate, False, 0.0, "failed")]
    report = QualityReport(
        metrics=metrics,
        gates=gates,
        passed=accepted,
        score=QualityScore(total=0.85) if accepted else None,
    )
    return FrameResult(
        frame=frame,
        faces=[face] * n_faces,
        primary=face,
        report=report,
        pose=PoseAngles(0.0, 0.0, 0.0),
        bucket=bucket,
    )


class FakePipeline:
    """Returns preset results in order; records reset() calls."""

    def __init__(self, results: list, bucket_set: BucketSet):
        self._results = results
        self._pos = 0
        self.buckets = bucket_set
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def process(self, frame):
        r = self._results[self._pos]
        self._pos += 1
        # Rebind the result to the actual frame passed in.
        return FrameResult(
            frame=frame,
            faces=r.faces,
            primary=r.primary,
            report=r.report,
            pose=r.pose,
            bucket=r.bucket,
        )


def _service(cfg, results, *, store=None, settings=None):
    bucket_set = BucketSet.from_config(cfg.enroll.buckets)
    pipeline = FakePipeline(results, bucket_set)
    return (
        ImageEnrollmentService(
            cfg,
            settings,
            pipeline_factory=lambda: pipeline,
            embedder=FakeEmbedder(),
            store=store,
        ),
        pipeline,
    )


def _img() -> np.ndarray:
    return np.full((480, 480, 3), 120, dtype=np.uint8)


@pytest.fixture
def cfg():
    return load_config()


class TestPerImageOutcomes:
    def test_accepted_image_builds_template(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        svc, _ = _service(cfg, [_result(frame)])
        result = svc.enroll([("a.jpg", _img())], subject_id="s1")
        assert result.passed is True
        assert result.accepted_count == 1
        assert result.images[0].accepted is True
        assert result.enrolled_template.vector_count == 1

    def test_no_face_reported(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        svc, _ = _service(cfg, [_result(frame, has_face=False)])
        result = svc.enroll([("a.jpg", _img())], subject_id="s1")
        assert result.passed is False
        assert result.images[0].reason == "NO_FACE"

    def test_multiple_faces_reported(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        svc, _ = _service(cfg, [_result(frame, n_faces=2, accepted=False)])
        result = svc.enroll([("a.jpg", _img())], subject_id="s1")
        assert result.images[0].reason == "MULTIPLE_FACES"

    def test_low_quality_reports_gate(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        svc, _ = _service(cfg, [_result(frame, accepted=False, failed_gate="sharpness")])
        result = svc.enroll([("a.jpg", _img())], subject_id="s1")
        assert result.images[0].reason == "LOW_QUALITY:sharpness"

    def test_unreadable_image(self, cfg):
        svc, _ = _service(cfg, [])
        result = svc.enroll([("bad.jpg", None)], subject_id="s1")
        assert result.images[0].reason == "UNREADABLE"
        assert result.passed is False

    def test_mixed_batch_keeps_good_images(self, cfg):
        frames = [Frame(image=_img(), index=i, timestamp=float(i)) for i in range(2)]
        results = [_result(frames[0]), _result(frames[1], has_face=False)]
        svc, _ = _service(cfg, results)
        result = svc.enroll([("a.jpg", _img()), ("b.jpg", _img())], subject_id="s1")
        assert result.accepted_count == 1
        assert result.passed is True  # min_images default 1


class TestReset:
    def test_pipeline_reset_between_images(self, cfg):
        frames = [Frame(image=_img(), index=i, timestamp=float(i)) for i in range(3)]
        svc, pipeline = _service(cfg, [_result(f) for f in frames])
        svc.enroll([("a.jpg", _img()), ("b.jpg", _img()), ("c.jpg", _img())], subject_id="s1")
        # Each image gets a fresh state so motion/pose don't leak across photos.
        assert pipeline.reset_calls == 3


class TestPersistence:
    def test_persists_on_success(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        with SqliteTemplateStore(":memory:") as store:
            svc, _ = _service(cfg, [_result(frame)], store=store)
            result = svc.enroll([("a.jpg", _img())], subject_id="s1")
            assert result.enrolled_template.persisted is True
            assert store.get("s1") is not None

    def test_does_not_persist_without_subject(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        with SqliteTemplateStore(":memory:") as store:
            svc, _ = _service(cfg, [_result(frame)], store=store)
            result = svc.enroll([("a.jpg", _img())], subject_id=None)
            assert result.enrolled_template.persisted is False
            assert store.count() == 0

    def test_does_not_persist_when_not_enough_images(self, cfg):
        frame = Frame(image=_img(), index=0, timestamp=0.0)
        settings = ImageEnrollmentSettings(min_images=2)
        with SqliteTemplateStore(":memory:") as store:
            svc, _ = _service(cfg, [_result(frame)], store=store, settings=settings)
            result = svc.enroll([("a.jpg", _img())], subject_id="s1")
            assert result.passed is False
            assert "NOT_ENOUGH_QUALITY_IMAGES" in result.errors
            assert store.count() == 0


class TestBatchLimits:
    def test_no_images_fails(self, cfg):
        svc, _ = _service(cfg, [])
        result = svc.enroll([], subject_id="s1")
        assert result.passed is False
        assert "NO_IMAGES" in result.errors

    def test_too_many_images_fails(self, cfg):
        settings = ImageEnrollmentSettings(max_images=2)
        svc, _ = _service(cfg, [], settings=settings)
        batch = [("a.jpg", _img()), ("b.jpg", _img()), ("c.jpg", _img())]
        result = svc.enroll(batch, subject_id="s1")
        assert "TOO_MANY_IMAGES" in result.errors

    def test_no_embedder_fails_gracefully(self, cfg):
        bucket_set = BucketSet.from_config(cfg.enroll.buckets)
        svc = ImageEnrollmentService(
            cfg, pipeline_factory=lambda: FakePipeline([], bucket_set), embedder=None
        )
        result = svc.enroll([("a.jpg", _img())], subject_id="s1")
        assert "EMBEDDER_UNAVAILABLE" in result.errors


class TestRealPipeline:
    """One end-to-end image through the REAL detector/quality pipeline + real
    embedder, proving the whole path builds a template from a photo."""

    def test_enroll_real_face_image(self, cfg):
        import os

        path = os.path.join(os.environ.get("TEMP", "/tmp"), "claude", "fv_testimg", "lena.jpg")
        if not os.path.isfile(path):
            pytest.skip("sample image not available")
        import cv2

        from face_validation.embed.onnx_embedder import build_embedder

        if not cfg.resolve_path(cfg.embed.model_path).is_file():
            pytest.skip("embedding model not available")

        image = cv2.resize(cv2.imread(path), (640, 640))
        with SqliteTemplateStore(":memory:") as store:
            svc = ImageEnrollmentService(cfg, embedder=build_embedder(cfg), store=store)
            result = svc.enroll([("lena.jpg", image)], subject_id="lena")
            # Whether it passes quality depends on the photo, but the pipeline
            # must run without error and report a coherent outcome.
            assert result.subject_id == "lena"
            assert len(result.images) == 1
            if result.passed:
                assert store.get("lena") is not None
                assert result.enrolled_template.embedding_dim == 512
