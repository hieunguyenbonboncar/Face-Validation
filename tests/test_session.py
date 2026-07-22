"""Tests for the guided enrollment state machine.

These drive the session with synthetic FrameResults, so they exercise the real
state transitions without a camera. The happy-path test is the executable form
of the Phase 3 DoD: a cooperative subject reaches DONE with a diverse frame set.
"""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import load_config
from face_validation.enroll.buckets import NO_BUCKET, BucketSet
from face_validation.enroll.session import EnrollSession
from face_validation.events import EnrollState, FailReason, Guidance
from face_validation.pipeline import FrameResult
from face_validation.pose.estimator import PoseAngles
from face_validation.quality.evaluator import QualityReport
from face_validation.quality.metrics import FaceMetrics
from face_validation.quality.scorer import QualityScore
from face_validation.types import BBox, Face, Frame

W, H = 1280, 720


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def bucket_set(cfg):
    return BucketSet.from_config(cfg.enroll.buckets)


def _aligned_bbox() -> BBox:
    """A bbox centered in the default guide with an in-range fill -> ALIGNED."""
    # Guide center ~ (640, 331); min diameter ~ 345 px. A 276 px square fills ~0.8.
    cx, cy, side = 640.0, 331.0, 276.0
    return BBox(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def _offcenter_bbox() -> BBox:
    b = _aligned_bbox()
    return BBox(b.x1 + 400, b.y1, b.x2 + 400, b.y2)


def make_result(
    *,
    ts: float,
    has_face: bool = True,
    n_faces: int = 1,
    accepted: bool = True,
    aligned: bool = True,
    bucket: str = "FRONTAL",
    yaw: float = 0.0,
    pitch: float = 0.0,
    score: float = 0.85,
    lmk_shift: float = 0.0,
) -> FrameResult:
    image = np.zeros((H, W, 3), dtype=np.uint8)
    frame = Frame(image=image, index=int(ts * 30), timestamp=ts)

    if not has_face:
        return FrameResult(frame=frame, faces=[], primary=None, report=None)

    bbox = _aligned_bbox() if aligned else _offcenter_bbox()
    # Eyes 100 px apart; shift lets consecutive captures look distinct to dedup.
    lmk = np.array(
        [[300, 300], [400, 300], [350, 350], [310, 400], [390, 400]], dtype=np.float32
    ) + np.array([lmk_shift, 0.0], dtype=np.float32)
    primary = Face(bbox=bbox, landmarks=lmk, det_score=0.95)
    faces = [primary] * n_faces

    metrics = FaceMetrics(
        det_score=0.95,
        face_count=n_faces,
        face_size_ratio=0.4,
        edge_margin_ratio=0.1,
        centering=0.05,
        roll_deg=0.0,
        motion=0.0,
        sharpness=200.0,
        brightness=128.0,
        contrast=50.0,
    )
    report = QualityReport(
        metrics=metrics,
        gates=[],
        passed=accepted,
        score=QualityScore(total=score) if accepted else None,
    )
    return FrameResult(
        frame=frame,
        faces=faces,
        primary=primary,
        report=report,
        pose=PoseAngles(yaw=yaw, pitch=pitch, roll=0.0),
        bucket=bucket,
    )


def _bucket_center(bucket_set, name):
    b = bucket_set.get(name)
    return b.yaw_center, b.pitch_center


class TestIdle:
    def test_starts_idle(self, cfg):
        assert EnrollSession(cfg).state == EnrollState.IDLE

    def test_no_face_asks_to_show_face(self, cfg):
        s = EnrollSession(cfg)
        u = s.update(make_result(ts=0.0, has_face=False))
        assert u.guidance == Guidance.SHOW_FACE
        assert s.state == EnrollState.IDLE

    def test_needs_stable_frames_before_aligning(self, cfg):
        s = EnrollSession(cfg)
        n = cfg.enroll.session.idle_stable_frames
        for i in range(n - 1):
            s.update(make_result(ts=i * 0.1))
            assert s.state == EnrollState.IDLE
        s.update(make_result(ts=n * 0.1))
        assert s.state == EnrollState.ALIGNING

    def test_two_faces_block_start(self, cfg):
        s = EnrollSession(cfg)
        for i in range(cfg.enroll.session.idle_stable_frames + 2):
            u = s.update(make_result(ts=i * 0.1, n_faces=2))
        assert u.guidance == Guidance.ONE_PERSON_ONLY
        assert s.state == EnrollState.IDLE


def _advance_to_capturing(s, cfg, start_ts=0.0):
    ts = start_ts
    for _ in range(cfg.enroll.session.idle_stable_frames):
        s.update(make_result(ts=ts))
        ts += 0.1
    # First aligned+accepted frame in ALIGNING enters CAPTURING.
    s.update(make_result(ts=ts))
    ts += 0.1
    assert s.state == EnrollState.CAPTURING
    return ts


class TestAligning:
    def test_off_center_face_gets_center_hint(self, cfg):
        s = EnrollSession(cfg)
        for i in range(cfg.enroll.session.idle_stable_frames):
            s.update(make_result(ts=i * 0.1))
        u = s.update(make_result(ts=1.0, aligned=False))
        assert s.state == EnrollState.ALIGNING
        assert u.guidance == Guidance.CENTER_FACE

    def test_aligned_and_accepted_enters_capturing(self, cfg):
        s = EnrollSession(cfg)
        _advance_to_capturing(s, cfg)
        assert s.state == EnrollState.CAPTURING

    def test_lost_face_returns_to_idle(self, cfg):
        s = EnrollSession(cfg)
        for i in range(cfg.enroll.session.idle_stable_frames):
            s.update(make_result(ts=i * 0.1))
        assert s.state == EnrollState.ALIGNING
        s.update(make_result(ts=1.0, has_face=False))
        assert s.state == EnrollState.IDLE


class TestCapturing:
    def test_captures_into_bucket(self, cfg):
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        u = s.update(make_result(ts=ts, bucket="FRONTAL", lmk_shift=50))
        assert u.total_captured >= 1

    def test_lost_face_beyond_timeout_returns_to_aligning(self, cfg, bucket_set):
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        s.update(make_result(ts=ts, bucket="FRONTAL", lmk_shift=10))
        # Face gone for longer than lost_face_seconds.
        gap = cfg.enroll.session.lost_face_seconds + 1.0
        s.update(make_result(ts=ts + gap, has_face=False))
        assert s.state == EnrollState.ALIGNING

    def test_steers_toward_frontal_first(self, cfg, bucket_set):
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        # Sitting in a dead zone (no bucket): should be steered to FRONTAL.
        u = s.update(make_result(ts=ts, bucket=NO_BUCKET, yaw=12.0, pitch=0.0))
        assert u.guidance == Guidance.FACE_FORWARD

    def test_full_bucket_still_upgrades_with_a_better_frame(self, cfg):
        """Regression: a full bucket must keep its top-K while other buckets are
        unfilled — a later higher-quality frame replaces a weaker one."""
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        capacity = cfg.enroll.buckets[0].capacity  # FRONTAL
        # Fill FRONTAL with deliberately weak, distinct frames.
        for i in range(capacity):
            ts += 0.5
            s.update(
                make_result(ts=ts, bucket="FRONTAL", score=0.30, lmk_shift=i * 40 + 40)
            )
        assert any(p.name == "FRONTAL" and p.filled for p in s._progress())
        weakest_before = min(
            f.score for f in s._collector.all_captured() if f.bucket == "FRONTAL"
        )
        assert weakest_before == pytest.approx(0.30)
        # A much better frontal frame arrives while other buckets are unfilled.
        ts += 0.5
        s.update(make_result(ts=ts, bucket="FRONTAL", score=0.95, lmk_shift=999 % 300))
        frontal_scores = sorted(
            f.score for f in s._collector.all_captured() if f.bucket == "FRONTAL"
        )
        assert frontal_scores[-1] == pytest.approx(0.95)  # the better frame got in
        # Exactly one weak frame was replaced (bucket stays at capacity).
        assert len(frontal_scores) == capacity
        assert sum(1 for x in frontal_scores if x == pytest.approx(0.30)) == capacity - 1


class TestHappyPath:
    def test_full_enrollment_reaches_done(self, cfg, bucket_set):
        """The Phase 3 DoD: a cooperative subject completes enrollment."""
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)

        shift = 0
        # Feed distinct, well-spaced captures for each bucket until done.
        for _ in range(400):
            if s.state.is_terminal:
                break
            # Pick the first unfilled bucket from progress.
            target = next((p.name for p in s._progress() if not p.filled), None)
            if target is None:
                target = "FRONTAL"
            yaw, pitch = _bucket_center(bucket_set, target)
            shift += 35  # each capture is a visibly different pose -> not a dup
            ts += 0.5  # beyond the min capture interval
            s.update(make_result(ts=ts, bucket=target, yaw=yaw, pitch=pitch, lmk_shift=shift % 300))

        assert s.state == EnrollState.DONE
        assert s.result is not None
        assert len(s.result.frames) >= 1
        # Diversity: the selected set spans multiple buckets.
        assert len({f.bucket for f in s.result.frames}) >= 2

    def test_completion_emits_events(self, cfg, bucket_set):
        from face_validation.events import EnrollCompleted

        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        shift = 0
        completed = False
        for _ in range(400):
            if s.state.is_terminal:
                break
            target = next((p.name for p in s._progress() if not p.filled), "FRONTAL")
            yaw, pitch = _bucket_center(bucket_set, target)
            shift += 35
            ts += 0.5
            u = s.update(
                make_result(ts=ts, bucket=target, yaw=yaw, pitch=pitch, lmk_shift=shift % 300)
            )
            if any(isinstance(e, EnrollCompleted) for e in u.events):
                completed = True
        assert completed


class TestTimeout:
    def test_timeout_without_required_bucket_fails(self, cfg, bucket_set):
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        # Capture only LEFT (FRONTAL is required and stays empty), then time out.
        yaw, pitch = _bucket_center(bucket_set, "LEFT")
        s.update(make_result(ts=ts, bucket="LEFT", yaw=yaw, pitch=pitch, lmk_shift=20))
        timeout = cfg.enroll.session.capture_timeout_seconds
        u = s.update(make_result(ts=ts + timeout + 1.0, bucket="LEFT", yaw=yaw, pitch=pitch))
        assert s.state == EnrollState.FAILED
        from face_validation.events import EnrollFailed

        assert any(isinstance(e, EnrollFailed) and e.reason == FailReason.TIMEOUT for e in u.events)

    def test_timeout_with_required_bucket_succeeds(self, cfg, bucket_set):
        s = EnrollSession(cfg)
        ts = _advance_to_capturing(s, cfg)
        # Fill FRONTAL (the only required bucket).
        for i in range(cfg.enroll.buckets[0].capacity):
            ts += 0.5
            s.update(make_result(ts=ts, bucket="FRONTAL", lmk_shift=i * 40 + 40))
        assert any(p.name == "FRONTAL" and p.filled for p in s._progress())
        # Now time out before the other buckets fill.
        timeout = cfg.enroll.session.capture_timeout_seconds
        s.update(make_result(ts=ts + timeout + 1.0, bucket=NO_BUCKET, yaw=50.0))
        assert s.state in (EnrollState.PROCESSING, EnrollState.DONE)
        # One more frame drives PROCESSING -> DONE.
        if s.state == EnrollState.PROCESSING:
            s.update(make_result(ts=ts + timeout + 1.1, bucket=NO_BUCKET, yaw=50.0))
        assert s.state == EnrollState.DONE


class TestReset:
    def test_reset_returns_to_idle(self, cfg):
        s = EnrollSession(cfg)
        _advance_to_capturing(s, cfg)
        s.reset()
        assert s.state == EnrollState.IDLE
        assert s.result is None
