"""Pose buckets — the coarse (yaw, pitch) cells enrollment tries to fill.

A frame is assigned to at most one bucket. The gaps between bucket ranges are
deliberate dead zones (PROJECT.md §6): a frame whose smoothed pose lands between
two buckets is assigned to neither. That gap is what stops the guidance from
flickering back and forth at a boundary when the pose estimate wobbles by a
degree or two.

Phase 2 only assigns; it does not collect or count. Keeping top-K frames per
bucket and driving the enrollment state machine is Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass

from face_validation.config import BucketConfig
from face_validation.pose.estimator import PoseAngles

# Sentinel returned when a pose falls in a dead zone or outside every bucket.
NO_BUCKET = ""


@dataclass(frozen=True)
class Bucket:
    """One pose cell. Ranges are inclusive, in degrees."""

    name: str
    yaw_min: float
    yaw_max: float
    pitch_min: float
    pitch_max: float
    capacity: int  # target frame count; consumed by the Phase 3 collector

    def contains(self, pose: PoseAngles) -> bool:
        return (
            self.yaw_min <= pose.yaw <= self.yaw_max
            and self.pitch_min <= pose.pitch <= self.pitch_max
        )

    @property
    def yaw_center(self) -> float:
        return 0.5 * (self.yaw_min + self.yaw_max)

    @property
    def pitch_center(self) -> float:
        return 0.5 * (self.pitch_min + self.pitch_max)

    @staticmethod
    def from_config(c: BucketConfig) -> Bucket:
        return Bucket(
            name=c.name,
            yaw_min=c.yaw_min,
            yaw_max=c.yaw_max,
            pitch_min=c.pitch_min,
            pitch_max=c.pitch_max,
            capacity=c.capacity,
        )


class BucketSet:
    """The full set of buckets, with overlap validation and assignment."""

    def __init__(self, buckets: list[Bucket]) -> None:
        if not buckets:
            raise ValueError("BucketSet requires at least one bucket")
        names = [b.name for b in buckets]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate bucket names: {names}")
        self._buckets = buckets
        self._by_name = {b.name: b for b in buckets}
        self._assert_disjoint()

    def _assert_disjoint(self) -> None:
        # Reject buckets whose *interiors* overlap: that would make assignment
        # order-dependent over a whole region and hide the dead zones. Touching
        # along a shared edge (strict inequality below) is allowed — e.g. LEFT's
        # yaw_max and UP's yaw_min both sit at -15. A pose landing exactly on
        # such a measure-zero boundary deterministically takes the first-listed
        # bucket, which is harmless.
        for i, a in enumerate(self._buckets):
            for b in self._buckets[i + 1 :]:
                yaw_overlap = a.yaw_min < b.yaw_max and b.yaw_min < a.yaw_max
                pitch_overlap = a.pitch_min < b.pitch_max and b.pitch_min < a.pitch_max
                if yaw_overlap and pitch_overlap:
                    raise ValueError(
                        f"buckets '{a.name}' and '{b.name}' overlap in (yaw, pitch); "
                        f"bucket interiors must be disjoint so dead zones are explicit"
                    )

    @property
    def buckets(self) -> list[Bucket]:
        return list(self._buckets)

    @property
    def names(self) -> list[str]:
        return [b.name for b in self._buckets]

    def get(self, name: str) -> Bucket:
        return self._by_name[name]

    def assign(self, pose: PoseAngles) -> str:
        """Return the name of the bucket containing `pose`, or NO_BUCKET.

        Disjointness is enforced at construction, so at most one bucket matches.
        """
        for bucket in self._buckets:
            if bucket.contains(pose):
                return bucket.name
        return NO_BUCKET

    @staticmethod
    def from_config(configs: list[BucketConfig]) -> BucketSet:
        return BucketSet([Bucket.from_config(c) for c in configs])
