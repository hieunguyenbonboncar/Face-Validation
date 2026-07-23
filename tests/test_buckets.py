"""Tests for pose bucket assignment.

The dead-zone tests encode the anti-flicker design: a pose between two buckets
must belong to neither, so a wobbling estimate cannot bounce the guidance back
and forth at a boundary.
"""

from __future__ import annotations

import pytest

from face_validation.config import BucketConfig, load_config
from face_validation.enroll.buckets import NO_BUCKET, Bucket, BucketSet
from face_validation.pose.estimator import PoseAngles


def bcfg(name, yaw, pitch, capacity=2) -> BucketConfig:
    return BucketConfig(
        name=name,
        yaw_min=yaw[0],
        yaw_max=yaw[1],
        pitch_min=pitch[0],
        pitch_max=pitch[1],
        capacity=capacity,
    )


def pose(yaw: float, pitch: float) -> PoseAngles:
    return PoseAngles(yaw=yaw, pitch=pitch, roll=0.0)


@pytest.fixture(scope="module")
def default_buckets():
    return BucketSet.from_config(load_config().enroll.buckets)


class TestDefaultBucketSet:
    def test_default_config_buckets_are_valid(self, default_buckets):
        assert set(default_buckets.names) == {"FRONTAL", "LEFT", "RIGHT", "UP", "DOWN"}

    def test_frontal_center_assigns_frontal(self, default_buckets):
        assert default_buckets.assign(pose(0.0, 0.0)) == "FRONTAL"

    @pytest.mark.parametrize("bucket_name", ["FRONTAL", "LEFT", "RIGHT", "UP", "DOWN"])
    def test_bucket_centers(self, default_buckets, bucket_name):
        bucket = default_buckets.get(bucket_name)
        assert default_buckets.assign(pose(bucket.yaw_center, bucket.pitch_center)) == bucket_name

    def test_left_to_right_sweep_keeps_order(self, default_buckets):
        """A yaw sweep must go LEFT -> FRONTAL -> RIGHT, never LEFT -> RIGHT."""
        sequence = [default_buckets.assign(pose(y, 0.0)) for y in range(-60, 61, 1)]
        # Collapse consecutive duplicates to get the transition order.
        transitions = [sequence[0]]
        for b in sequence[1:]:
            if b != transitions[-1]:
                transitions.append(b)
        # Ignore leading/trailing dead zones outside the configured side buckets.
        core = [t for t in transitions if t != NO_BUCKET]
        assert core == ["LEFT", "FRONTAL", "RIGHT"]


class TestDeadZones:
    def test_outside_left_is_dead(self, default_buckets):
        left = default_buckets.get("LEFT")
        assert default_buckets.assign(pose(left.yaw_min - 1.0, left.pitch_center)) == NO_BUCKET

    def test_diagonal_between_buckets_is_dead(self, default_buckets):
        # High yaw and high pitch simultaneously matches no bucket.
        assert default_buckets.assign(pose(40.0, 25.0)) == NO_BUCKET

    def test_far_outside_is_dead(self, default_buckets):
        assert default_buckets.assign(pose(80.0, 0.0)) == NO_BUCKET


class TestBucketValidation:
    def test_overlapping_buckets_rejected(self):
        with pytest.raises(ValueError, match="overlap"):
            BucketSet([bcfg("A", (-10, 10), (-10, 10)), bcfg("B", (5, 20), (-10, 10))]).assign(
                pose(0, 0)
            )

    def test_overlapping_buckets_rejected_at_construction(self):
        with pytest.raises(ValueError, match="overlap"):
            BucketSet(
                [
                    Bucket.from_config(bcfg("A", (-10, 10), (-10, 10))),
                    Bucket.from_config(bcfg("B", (5, 20), (-10, 10))),
                ]
            )

    def test_non_overlapping_on_pitch_only_is_allowed(self):
        # Same yaw range but disjoint pitch ranges must be fine (UP vs DOWN).
        bs = BucketSet(
            [
                Bucket.from_config(bcfg("UP", (-15, 15), (12, 30))),
                Bucket.from_config(bcfg("DOWN", (-15, 15), (-30, -12))),
            ]
        )
        assert bs.assign(pose(0, 20)) == "UP"
        assert bs.assign(pose(0, -20)) == "DOWN"

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError, match="duplicate"):
            BucketSet(
                [
                    Bucket.from_config(bcfg("X", (-10, 10), (-10, 10))),
                    Bucket.from_config(bcfg("X", (20, 30), (-10, 10))),
                ]
            )

    def test_empty_bucketset_rejected(self):
        with pytest.raises(ValueError, match="at least one"):
            BucketSet([])


class TestBucketGeometry:
    def test_centers(self):
        b = Bucket.from_config(bcfg("LEFT", (-35, -15), (-15, 15)))
        assert b.yaw_center == pytest.approx(-25.0)
        assert b.pitch_center == pytest.approx(0.0)

    def test_boundaries_are_inclusive(self):
        b = Bucket.from_config(bcfg("F", (-10, 10), (-10, 10)))
        assert b.contains(pose(-10, -10))
        assert b.contains(pose(10, 10))
        assert not b.contains(pose(10.01, 0))
