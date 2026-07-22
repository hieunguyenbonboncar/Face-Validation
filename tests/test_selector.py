"""Tests for final frame selection (diversity first, then quality)."""

from __future__ import annotations

import numpy as np

from face_validation.enroll.collector import CapturedFrame
from face_validation.enroll.selector import select_frames
from face_validation.pose.estimator import PoseAngles
from face_validation.types import BBox


def cap(bucket: str, score: float, ts: float = 0.0) -> CapturedFrame:
    return CapturedFrame(
        image=np.zeros((2, 2, 3), dtype=np.uint8),
        landmarks=np.zeros((5, 2), dtype=np.float32),
        bbox=BBox(0, 0, 10, 10),
        bucket=bucket,
        score=score,
        timestamp=ts,
        pose=PoseAngles(0.0, 0.0, 0.0),
    )


class TestSelection:
    def test_empty_returns_empty(self):
        assert select_frames([], 5) == []

    def test_zero_n_returns_empty(self):
        assert select_frames([cap("FRONTAL", 0.9)], 0) == []

    def test_returns_all_when_fewer_than_n(self):
        frames = [cap("FRONTAL", 0.9), cap("LEFT", 0.8)]
        assert len(select_frames(frames, 5)) == 2

    def test_diversity_first_one_per_bucket_before_seconds(self):
        """With 3 buckets and n=3, the result must cover all three buckets even
        though FRONTAL has the two highest scores."""
        frames = [
            cap("FRONTAL", 0.95),
            cap("FRONTAL", 0.94),
            cap("LEFT", 0.70),
            cap("RIGHT", 0.60),
        ]
        selected = select_frames(frames, 3)
        assert {f.bucket for f in selected} == {"FRONTAL", "LEFT", "RIGHT"}

    def test_best_frame_per_bucket_is_taken_first(self):
        frames = [
            cap("FRONTAL", 0.5),
            cap("FRONTAL", 0.95),  # best frontal
            cap("LEFT", 0.8),
        ]
        selected = select_frames(frames, 2)
        # First round: best of each bucket -> 0.95 frontal + 0.8 left.
        assert sorted(f.score for f in selected) == [0.8, 0.95]

    def test_extra_slots_filled_by_global_score(self):
        frames = [
            cap("FRONTAL", 0.95),
            cap("FRONTAL", 0.90),
            cap("LEFT", 0.85),
        ]
        selected = select_frames(frames, 3)
        assert len(selected) == 3
        # All three taken; both frontals included.
        assert sum(1 for f in selected if f.bucket == "FRONTAL") == 2

    def test_leftover_slots_go_by_global_score_not_round_robin(self):
        """Regression: after covering each bucket once, remaining slots must go
        to the highest-scoring leftovers, not the next frame of the top bucket."""
        frames = [
            cap("FRONTAL", 0.95),
            cap("FRONTAL", 0.10),
            cap("LEFT", 0.80),
            cap("LEFT", 0.79),
            cap("RIGHT", 0.70),
        ]
        selected = select_frames(frames, 4)
        scores = sorted((f.score for f in selected), reverse=True)
        # Diversity picks 0.95, 0.80, 0.70; the 4th is LEFT 0.79, NOT FRONTAL 0.10.
        assert scores == [0.95, 0.80, 0.79, 0.70]

    def test_no_duplicates(self):
        frames = [cap("FRONTAL", 0.9), cap("LEFT", 0.8), cap("RIGHT", 0.7)]
        selected = select_frames(frames, 10)
        assert len({id(f) for f in selected}) == len(selected)

    def test_deterministic(self):
        frames = [cap("FRONTAL", 0.9, 1.0), cap("LEFT", 0.9, 2.0), cap("RIGHT", 0.9, 3.0)]
        a = select_frames(list(frames), 2)
        b = select_frames(list(frames), 2)
        assert [f.bucket for f in a] == [f.bucket for f in b]
