"""Frame -> detection -> quality assessment -> pose & bucket.

This module owns the whole per-frame path and knows nothing about rendering.
Phase 3 will bolt the enrollment state machine onto `FrameResult`; Phase 6
will port this file more or less line for line into C++.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from face_validation.config import AppConfig
from face_validation.detect.scrfd import ScrfdDetector
from face_validation.enroll.buckets import NO_BUCKET, BucketSet
from face_validation.pose.estimator import PoseAngles, PoseEstimator, PoseSmoother
from face_validation.quality.evaluator import QualityEvaluator, QualityReport, select_primary_face
from face_validation.types import Face, Frame


@dataclass
class FrameResult:
    """Outcome of processing a single frame."""

    frame: Frame
    faces: list[Face]
    primary: Face | None
    report: QualityReport | None
    pose: PoseAngles | None = None  # smoothed head pose of the primary face
    bucket: str = NO_BUCKET  # pose bucket, or NO_BUCKET (dead zone / no face)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.report is not None and self.report.passed

    @property
    def score(self) -> float:
        return self.report.total if self.report is not None else 0.0


class ValidationPipeline:
    def __init__(self, cfg: AppConfig, *, force_full_metrics: bool = False) -> None:
        if cfg.detector is None or cfg.quality is None:
            raise ValueError("AppConfig is missing detector or quality section")
        if cfg.pose is None or cfg.enroll is None:
            raise ValueError("AppConfig is missing pose or enroll section")
        self._cfg = cfg
        self._detector = ScrfdDetector(cfg.detector, cfg.resolve_path(cfg.detector.model_path))
        self._evaluator = QualityEvaluator(cfg.quality)
        self._pose_estimator = PoseEstimator(cfg.pose)
        self._pose_smoother = PoseSmoother(cfg.pose)
        self._buckets = BucketSet.from_config(cfg.enroll.buckets)
        self._force_full = force_full_metrics
        self._had_face = False

    @property
    def detector_input_size(self) -> tuple[int, int]:
        return self._detector.input_size

    @property
    def buckets(self) -> BucketSet:
        return self._buckets

    def reset(self) -> None:
        """Clear all cross-frame state (motion baseline, pose smoothing).

        Used when the next frame is unrelated to the last — e.g. processing a set
        of independent enrollment photos, where image N's motion must not be
        measured against image N-1's landmarks.
        """
        self._evaluator.reset()
        self._pose_smoother.reset()
        self._had_face = False

    def process(self, frame: Frame) -> FrameResult:
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        faces = self._detector.detect(frame.image)
        timings["detect"] = (time.perf_counter() - t0) * 1000.0

        primary = select_primary_face(faces, frame.width, frame.height)

        if primary is None:
            # Losing the face invalidates both the motion baseline and the pose
            # smoothing history: whatever we see next is a new acquisition.
            if self._had_face:
                self._evaluator.reset()
                self._pose_smoother.reset()
                self._had_face = False
            return FrameResult(
                frame=frame, faces=faces, primary=None, report=None, timings_ms=timings
            )

        self._had_face = True

        t1 = time.perf_counter()
        report = self._evaluator.evaluate(
            frame, primary, face_count=len(faces), force_full=self._force_full
        )
        timings["quality"] = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        pose, bucket = self._estimate_pose(frame, primary)
        timings["pose"] = (time.perf_counter() - t2) * 1000.0

        return FrameResult(
            frame=frame,
            faces=faces,
            primary=primary,
            report=report,
            pose=pose,
            bucket=bucket,
            timings_ms=timings,
        )

    def _estimate_pose(self, frame: Frame, face: Face) -> tuple[PoseAngles | None, str]:
        raw = self._pose_estimator.estimate(face, frame.width, frame.height)
        if raw is None:
            # solvePnP occasionally fails to converge on a degenerate landmark
            # set. Drop the frame's pose rather than smoothing in a garbage
            # value that would drag the median off for several frames.
            return None, NO_BUCKET
        smoothed = self._pose_smoother.update(raw, frame.timestamp)
        return smoothed, self._buckets.assign(smoothed)
