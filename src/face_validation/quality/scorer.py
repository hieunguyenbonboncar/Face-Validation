"""Second tier: turn raw metrics into a single [0, 1] quality score.

Each metric is normalized independently, then combined with configured weights.

Weights are renormalized over the components actually available. That is what
lets `pose` sit in the config today, contributing nothing, and start
contributing in Phase 2 without a single change to this file — and it means a
score is always on the same [0, 1] scale regardless of which components exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from face_validation.config import QualityConfig
from face_validation.quality.metrics import FaceMetrics


@dataclass
class QualityScore:
    total: float
    components: dict[str, float] = field(default_factory=dict)
    used_weights: dict[str, float] = field(default_factory=dict)

    def explain(self) -> str:
        parts = [f"{k}={v:.2f}*{self.used_weights[k]:.2f}" for k, v in self.components.items()]
        return f"score={self.total:.3f} <- " + " + ".join(parts)


class QualityScorer:
    def __init__(self, cfg: QualityConfig) -> None:
        self._cfg = cfg

    def score(self, m: FaceMetrics) -> QualityScore:
        n = self._cfg.normalize
        components: dict[str, float] = {
            "face_size": n.face_size.apply(m.face_size_ratio),
            "centering": 1.0 - min(1.0, m.centering / max(1e-6, n.centering_max_offset)),
            "det_score": n.det_score.apply(m.det_score),
        }

        if m.sharpness is not None:
            components["sharpness"] = n.sharpness.apply(m.sharpness)

        if m.brightness is not None and m.contrast is not None:
            mix = self._cfg.illumination_mix
            components["illumination"] = mix["brightness"] * n.brightness.apply(m.brightness) + mix[
                "contrast"
            ] * n.contrast.apply(m.contrast)

        # `pose` is intentionally absent until Phase 2 lands the estimator.

        weights = {k: self._cfg.weights[k] for k in components if k in self._cfg.weights}
        total_weight = sum(weights.values())
        if total_weight <= 0.0:
            return QualityScore(total=0.0, components=components, used_weights=weights)

        total = sum(components[k] * w for k, w in weights.items()) / total_weight
        return QualityScore(total=float(total), components=components, used_weights=weights)
