"""Enrollment: pose buckets, placement guide, and the session state machine."""

from face_validation.enroll.buckets import NO_BUCKET, Bucket, BucketSet
from face_validation.enroll.collector import BucketCollector, CapturedFrame, CaptureOutcome
from face_validation.enroll.guide import (
    GuideAlignment,
    GuideRegion,
    GuideState,
    evaluate_alignment,
)
from face_validation.enroll.selector import select_frames
from face_validation.enroll.session import EnrollResult, EnrollSession

__all__ = [
    "NO_BUCKET",
    "Bucket",
    "BucketSet",
    "BucketCollector",
    "CaptureOutcome",
    "CapturedFrame",
    "GuideAlignment",
    "GuideRegion",
    "GuideState",
    "evaluate_alignment",
    "select_frames",
    "EnrollResult",
    "EnrollSession",
]
