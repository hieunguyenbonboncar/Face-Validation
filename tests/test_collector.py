"""Tests for per-bucket collection and de-duplication."""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import load_config
from face_validation.enroll.buckets import BucketSet
from face_validation.enroll.collector import BucketCollector, CapturedFrame, CaptureOutcome
from face_validation.pose.estimator import PoseAngles
from face_validation.types import BBox

# Eyes 100 px apart, so a landmark shift of D px = D/100 in normalized units.
_BASE_LMK = np.array([[300, 300], [400, 300], [350, 350], [310, 400], [390, 400]], dtype=np.float32)


@pytest.fixture(scope="module")
def buckets():
    return BucketSet.from_config(load_config().enroll.buckets)


@pytest.fixture
def collector(buckets):
    return BucketCollector(buckets, load_config().enroll.session)


def frame(bucket: str, score: float, ts: float, shift: float = 0.0) -> CapturedFrame:
    lmk = _BASE_LMK + np.array([shift, 0.0], dtype=np.float32)
    return CapturedFrame(
        image=np.zeros((4, 4, 3), dtype=np.uint8),
        landmarks=lmk,
        bbox=BBox(300, 300, 400, 420),
        bucket=bucket,
        score=score,
        timestamp=ts,
        pose=PoseAngles(0.0, 0.0, 0.0),
    )


class TestBasicCapture:
    def test_first_capture_accepted(self, collector):
        assert collector.try_capture(frame("FRONTAL", 0.8, 0.0)) == CaptureOutcome.CAPTURED
        assert collector.count("FRONTAL") == 1

    def test_fills_to_capacity(self, collector):
        # FRONTAL capacity is 3. Spread out in time and pose to avoid dedup.
        for i in range(3):
            out = collector.try_capture(frame("FRONTAL", 0.8, i * 1.0, shift=i * 30))
            assert out == CaptureOutcome.CAPTURED
        assert collector.filled("FRONTAL")

    def test_capacity_respected(self, collector):
        for i in range(5):
            collector.try_capture(frame("FRONTAL", 0.8, i * 1.0, shift=i * 30))
        assert collector.count("FRONTAL") == collector.capacity("FRONTAL")


class TestRateLimit:
    def test_capture_too_soon_rejected(self, collector):
        assert collector.try_capture(frame("FRONTAL", 0.8, 0.0)) == CaptureOutcome.CAPTURED
        # min_capture_interval default 0.3 s; 0.1 s later is too soon.
        assert (
            collector.try_capture(frame("FRONTAL", 0.9, 0.1, shift=40))
            == CaptureOutcome.REJECTED_TOO_SOON
        )
        assert collector.count("FRONTAL") == 1


class TestDeduplication:
    def test_near_duplicate_rejected(self, collector):
        collector.try_capture(frame("FRONTAL", 0.8, 0.0))
        # Same pose (tiny shift), enough time passed, lower score -> duplicate.
        out = collector.try_capture(frame("FRONTAL", 0.7, 1.0, shift=2))
        assert out == CaptureOutcome.REJECTED_DUPLICATE
        assert collector.count("FRONTAL") == 1

    def test_near_duplicate_upgrades_if_better(self, collector):
        collector.try_capture(frame("FRONTAL", 0.7, 0.0))
        out = collector.try_capture(frame("FRONTAL", 0.9, 1.0, shift=2))
        assert out == CaptureOutcome.UPGRADED
        assert collector.count("FRONTAL") == 1
        assert collector.all_captured()[0].score == pytest.approx(0.9)

    def test_distinct_pose_within_bucket_is_new(self, collector):
        collector.try_capture(frame("FRONTAL", 0.8, 0.0))
        # 30 px shift on a 100 px iod = 0.30 normalized > dedup 0.15 -> new.
        out = collector.try_capture(frame("FRONTAL", 0.8, 1.0, shift=30))
        assert out == CaptureOutcome.CAPTURED
        assert collector.count("FRONTAL") == 2


class TestFullBucketReplacement:
    def test_full_bucket_replaces_weakest_if_better(self, collector):
        # LEFT capacity is 2. Fill with two distinct low-scoring poses.
        assert collector.try_capture(frame("LEFT", 0.5, 0.0, shift=0)) == CaptureOutcome.CAPTURED
        assert collector.try_capture(frame("LEFT", 0.6, 1.0, shift=40)) == CaptureOutcome.CAPTURED
        assert collector.filled("LEFT")
        # A better, distinct frame replaces the 0.5 one.
        out = collector.try_capture(frame("LEFT", 0.9, 2.0, shift=80))
        assert out == CaptureOutcome.UPGRADED
        scores = sorted(f.score for f in collector.all_captured())
        assert scores == pytest.approx([0.6, 0.9])

    def test_full_bucket_rejects_weaker(self, collector):
        collector.try_capture(frame("LEFT", 0.7, 0.0, shift=0))
        collector.try_capture(frame("LEFT", 0.8, 1.0, shift=40))
        out = collector.try_capture(frame("LEFT", 0.5, 2.0, shift=80))
        assert out == CaptureOutcome.REJECTED_FULL


class TestAggregateState:
    def test_all_filled_and_required_filled(self, collector, buckets):
        for b in buckets.buckets:
            for i in range(b.capacity):
                collector.try_capture(
                    frame(b.name, 0.8, len(collector.all_captured()) + i, shift=i * 30)
                )
        # Re-capture deterministically until every bucket is full.
        ts = 100.0
        for b in buckets.buckets:
            while not collector.filled(b.name):
                ts += 1.0
                collector.try_capture(frame(b.name, 0.8, ts, shift=int(ts) % 5 * 30))
        assert collector.all_filled()
        assert collector.required_filled(["FRONTAL"])

    def test_reset_clears_everything(self, collector):
        collector.try_capture(frame("FRONTAL", 0.8, 0.0))
        collector.reset()
        assert collector.count("FRONTAL") == 0
        assert not collector.all_captured()
