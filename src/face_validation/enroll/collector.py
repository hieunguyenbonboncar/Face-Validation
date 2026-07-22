"""Per-bucket frame collection with de-duplication.

Each bucket keeps up to `capacity` frames, the highest-scoring ones. Two frames
that are nearly identical — captured a few milliseconds apart, landmarks barely
moved — are not two data points; they are one moment sampled twice. Keeping both
would waste a slot that a genuinely different pose could use, so the collector
rejects near-duplicates and prefers diversity within the bucket.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from face_validation.config import SessionConfig
from face_validation.enroll.buckets import BucketSet
from face_validation.pose.estimator import PoseAngles
from face_validation.types import BBox


@dataclass
class CapturedFrame:
    """One kept frame plus everything Phase 4 needs to embed it.

    `image` is a private copy: the capture source reuses/overwrites its buffers,
    so holding the reference would let a later frame silently mutate a stored
    one.
    """

    image: np.ndarray  # BGR copy of the full frame
    landmarks: np.ndarray  # (5, 2) float32, source-frame pixels
    bbox: BBox
    bucket: str
    score: float
    timestamp: float
    pose: PoseAngles

    @property
    def interocular(self) -> float:
        return float(np.linalg.norm(self.landmarks[1] - self.landmarks[0]))


class CaptureOutcome(Enum):
    CAPTURED = "captured"  # added to a bucket that had room
    UPGRADED = "upgraded"  # replaced a lower-scoring or near-duplicate frame
    REJECTED_TOO_SOON = "rejected_too_soon"  # within min interval of last capture
    REJECTED_DUPLICATE = "rejected_duplicate"  # near-duplicate, not better than the existing
    REJECTED_FULL = "rejected_full"  # bucket full and candidate not better


def _landmark_distance(a: np.ndarray, b: np.ndarray, interocular: float) -> float:
    """Mean per-point landmark displacement, normalized by eye distance.

    Normalizing makes the de-dup threshold independent of how close the face is
    to the camera, exactly like the motion metric.
    """
    if interocular < 1e-3:
        return float("inf")
    return float(np.mean(np.linalg.norm(a - b, axis=1))) / interocular


class BucketCollector:
    def __init__(self, buckets: BucketSet, cfg: SessionConfig) -> None:
        self._buckets = buckets
        self._cfg = cfg
        self._capacity = {b.name: b.capacity for b in buckets.buckets}
        self._kept: dict[str, list[CapturedFrame]] = {b.name: [] for b in buckets.buckets}
        self._last_capture_ts: dict[str, float] = {}

    def reset(self) -> None:
        self._kept = {name: [] for name in self._capacity}
        self._last_capture_ts.clear()

    def capacity(self, bucket: str) -> int:
        return self._capacity[bucket]

    def count(self, bucket: str) -> int:
        return len(self._kept[bucket])

    def filled(self, bucket: str) -> bool:
        return self.count(bucket) >= self._capacity[bucket]

    def all_filled(self) -> bool:
        return all(self.filled(name) for name in self._capacity)

    def required_filled(self, required: list[str]) -> bool:
        return all(self.filled(name) for name in required)

    def counts(self) -> dict[str, int]:
        return {name: len(frames) for name, frames in self._kept.items()}

    def all_captured(self) -> list[CapturedFrame]:
        out: list[CapturedFrame] = []
        for frames in self._kept.values():
            out.extend(frames)
        return out

    def try_capture(self, frame: CapturedFrame) -> CaptureOutcome:
        bucket = frame.bucket
        kept = self._kept[bucket]

        # Rate-limit within a bucket: bursts of adjacent frames are the same
        # moment, and the min interval spreads captures out in time.
        last_ts = self._last_capture_ts.get(bucket)
        if (
            last_ts is not None
            and (frame.timestamp - last_ts) < self._cfg.min_capture_interval_seconds
        ):
            return CaptureOutcome.REJECTED_TOO_SOON

        # Near-duplicate check against everything already kept in this bucket.
        interocular = frame.interocular
        nearest_idx = -1
        nearest_dist = float("inf")
        for i, existing in enumerate(kept):
            dist = _landmark_distance(frame.landmarks, existing.landmarks, interocular)
            if dist < nearest_dist:
                nearest_dist, nearest_idx = dist, i

        if nearest_dist < self._cfg.landmark_dedup_distance:
            # Same pose as one we already have: keep only the better of the two.
            if frame.score > kept[nearest_idx].score:
                kept[nearest_idx] = frame
                self._last_capture_ts[bucket] = frame.timestamp
                return CaptureOutcome.UPGRADED
            return CaptureOutcome.REJECTED_DUPLICATE

        # Genuinely different pose within the bucket.
        if len(kept) < self._capacity[bucket]:
            kept.append(frame)
            self._last_capture_ts[bucket] = frame.timestamp
            return CaptureOutcome.CAPTURED

        # Bucket full: replace the weakest frame if this one is better.
        weakest_idx = min(range(len(kept)), key=lambda i: kept[i].score)
        if frame.score > kept[weakest_idx].score:
            kept[weakest_idx] = frame
            self._last_capture_ts[bucket] = frame.timestamp
            return CaptureOutcome.UPGRADED
        return CaptureOutcome.REJECTED_FULL
