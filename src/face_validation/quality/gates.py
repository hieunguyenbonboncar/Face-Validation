"""Hard gates — the first tier of quality checking.

A frame that fails any gate is rejected outright and never scored. Gates exist
so that the expensive work (pixel statistics now, embedding extraction later)
only ever runs on frames that already have a chance of being kept.

Gate order matters: `evaluate_stage_a` covers everything derivable from the
detector output alone, which is nearly free. Only if all of those pass does the
caller bother reading pixels for `evaluate_stage_b`.
"""

from __future__ import annotations

from dataclasses import dataclass

from face_validation.config import GateConfig
from face_validation.quality.metrics import FaceMetrics


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    value: float
    requirement: str  # human-readable, for the overlay and for logs

    def describe(self) -> str:
        mark = "OK" if self.passed else "FAIL"
        return f"[{mark}] {self.name}={self.value:.3f} ({self.requirement})"


def evaluate_stage_a(m: FaceMetrics, cfg: GateConfig) -> list[GateResult]:
    """Gates computable from detector geometry alone."""
    return [
        GateResult(
            "face_count",
            m.face_count == cfg.max_faces,
            float(m.face_count),
            f"== {cfg.max_faces}",
        ),
        GateResult(
            "det_score",
            m.det_score >= cfg.min_det_score,
            m.det_score,
            f">= {cfg.min_det_score}",
        ),
        GateResult(
            "face_size",
            m.face_size_ratio >= cfg.min_face_size_ratio,
            m.face_size_ratio,
            f">= {cfg.min_face_size_ratio}",
        ),
        GateResult(
            "in_frame",
            m.edge_margin_ratio >= cfg.min_edge_margin_ratio,
            m.edge_margin_ratio,
            f">= {cfg.min_edge_margin_ratio}",
        ),
        GateResult(
            "roll",
            abs(m.roll_deg) <= cfg.max_roll_deg,
            m.roll_deg,
            f"|roll| <= {cfg.max_roll_deg}",
        ),
        GateResult(
            "motion",
            m.motion <= cfg.max_motion,
            m.motion,
            f"<= {cfg.max_motion}",
        ),
    ]


def evaluate_stage_b(m: FaceMetrics, cfg: GateConfig) -> list[GateResult]:
    """Gates that need pixel statistics. Only call once stage A has passed."""
    if m.sharpness is None or m.brightness is None:
        raise ValueError("evaluate_stage_b requires sharpness and brightness to be computed")
    return [
        GateResult(
            "sharpness",
            m.sharpness >= cfg.min_sharpness,
            m.sharpness,
            f">= {cfg.min_sharpness}",
        ),
        GateResult(
            "brightness",
            cfg.brightness_min <= m.brightness <= cfg.brightness_max,
            m.brightness,
            f"in [{cfg.brightness_min}, {cfg.brightness_max}]",
        ),
    ]


def all_passed(gates: list[GateResult]) -> bool:
    return all(g.passed for g in gates)


def first_failure(gates: list[GateResult]) -> GateResult | None:
    for g in gates:
        if not g.passed:
            return g
    return None
