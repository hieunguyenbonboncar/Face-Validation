"""Staged quality evaluation: metrics -> gates -> score.

This is where the "cheap checks first" policy is actually enforced. Reading
pixels for sharpness costs roughly an order of magnitude more than the geometry
checks, so a frame where the passenger is simply too far away never reaches it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from face_validation.config import QualityConfig
from face_validation.quality import metrics as mx
from face_validation.quality.gates import GateResult, all_passed, evaluate_stage_a, evaluate_stage_b
from face_validation.quality.scorer import QualityScore, QualityScorer
from face_validation.types import Face, Frame


@dataclass
class QualityReport:
    """Everything known about one frame's suitability for enrollment."""

    metrics: mx.FaceMetrics
    gates: list[GateResult]
    passed: bool
    score: QualityScore | None  # None when a gate rejected the frame

    @property
    def total(self) -> float:
        return self.score.total if self.score is not None else 0.0

    def failed_gate_names(self) -> list[str]:
        return [g.name for g in self.gates if not g.passed]


class QualityEvaluator:
    def __init__(self, cfg: QualityConfig) -> None:
        self._cfg = cfg
        self._scorer = QualityScorer(cfg)
        self._stability = mx.StabilityTracker()

    def reset(self) -> None:
        """Call when the face is lost, so stale landmarks do not read as a jump."""
        self._stability.reset()

    def evaluate(
        self,
        frame: Frame,
        face: Face,
        face_count: int,
        *,
        force_full: bool = False,
    ) -> QualityReport:
        """Evaluate one face.

        `force_full` computes pixel metrics even when a cheap gate already
        failed. The live demo and the dataset recorder want that so the overlay
        can show every metric at all times; the enrollment pipeline does not.
        """
        m = mx.FaceMetrics(
            det_score=face.det_score,
            face_count=face_count,
            face_size_ratio=mx.face_size_ratio(face, frame.width),
            edge_margin_ratio=mx.edge_margin_ratio(face, frame.width, frame.height),
            centering=mx.centering(face, frame.width, frame.height),
            roll_deg=mx.roll_degrees(face),
            motion=self._stability.update(face, frame.timestamp),
        )

        gates = evaluate_stage_a(m, self._cfg.gates)
        stage_a_ok = all_passed(gates)

        if stage_a_ok or force_full:
            crop = mx.crop_face(frame.image, face)
            if crop is not None:
                m.sharpness = mx.sharpness(crop)
                m.brightness, m.contrast = mx.brightness_contrast(crop)
                gates = gates + evaluate_stage_b(m, self._cfg.gates)

        passed = all_passed(gates) and m.sharpness is not None
        score = self._scorer.score(m) if passed else None
        return QualityReport(metrics=m, gates=gates, passed=passed, score=score)


def select_primary_face(faces: list[Face], frame_width: int, frame_height: int) -> Face | None:
    """Pick the face being enrolled when several are visible.

    Largest box wins: the passenger standing at the kiosk is nearer than anyone
    behind them. Note this is only a *selection* rule — the `face_count` gate
    still rejects the frame outright when more than one face is present, because
    picking the biggest face is not the same as knowing whose face it is.
    """
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    cx, cy = frame_width / 2.0, frame_height / 2.0

    def rank(f: Face) -> tuple[float, float]:
        dist = float(np.hypot(f.bbox.cx - cx, f.bbox.cy - cy))
        return (f.bbox.area, -dist)

    return max(faces, key=rank)
