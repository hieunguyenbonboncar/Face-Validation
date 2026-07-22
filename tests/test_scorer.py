"""Tests for normalization, gates and the composite score."""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import Ramp, Trapezoid, load_config
from face_validation.quality.evaluator import select_primary_face
from face_validation.quality.gates import all_passed, evaluate_stage_a, evaluate_stage_b
from face_validation.quality.metrics import FaceMetrics
from face_validation.quality.scorer import QualityScorer
from face_validation.types import BBox, Face


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def good_metrics(**overrides) -> FaceMetrics:
    base = dict(
        det_score=0.95,
        face_count=1,
        face_size_ratio=0.40,
        edge_margin_ratio=0.10,
        centering=0.05,
        roll_deg=2.0,
        motion=0.1,
        sharpness=200.0,
        brightness=128.0,
        contrast=50.0,
    )
    base.update(overrides)
    return FaceMetrics(**base)


class TestRamp:
    def test_clamps_at_both_ends(self):
        r = Ramp(poor=10.0, good=20.0)
        assert r.apply(5.0) == 0.0
        assert r.apply(25.0) == 1.0
        assert r.apply(15.0) == pytest.approx(0.5)

    def test_degenerate_ramp_does_not_divide_by_zero(self):
        r = Ramp(poor=10.0, good=10.0)
        assert r.apply(9.0) == 0.0
        assert r.apply(11.0) == 1.0


class TestTrapezoid:
    def test_plateau_and_falloff(self):
        t = Trapezoid(hard_low=50, low=95, high=170, hard_high=200)
        assert t.apply(40) == 0.0
        assert t.apply(120) == 1.0
        assert t.apply(210) == 0.0
        assert 0.0 < t.apply(70) < 1.0
        assert 0.0 < t.apply(185) < 1.0

    def test_symmetric_around_plateau(self):
        t = Trapezoid(hard_low=0, low=100, high=200, hard_high=300)
        assert t.apply(50) == pytest.approx(t.apply(250))


class TestGates:
    def test_good_metrics_pass_everything(self, cfg):
        m = good_metrics()
        gates = evaluate_stage_a(m, cfg.quality.gates) + evaluate_stage_b(m, cfg.quality.gates)
        assert all_passed(gates), [g.describe() for g in gates if not g.passed]

    @pytest.mark.parametrize(
        ("override", "expected_gate"),
        [
            ({"face_count": 2}, "face_count"),
            ({"det_score": 0.5}, "det_score"),
            ({"face_size_ratio": 0.10}, "face_size"),
            ({"edge_margin_ratio": -0.01}, "in_frame"),
            ({"roll_deg": 35.0}, "roll"),
            ({"motion": 5.0}, "motion"),
        ],
    )
    def test_stage_a_rejections(self, cfg, override, expected_gate):
        gates = evaluate_stage_a(good_metrics(**override), cfg.quality.gates)
        failed = [g.name for g in gates if not g.passed]
        assert failed == [expected_gate]

    @pytest.mark.parametrize(
        ("override", "expected_gate"),
        [
            ({"sharpness": 5.0}, "sharpness"),
            ({"brightness": 20.0}, "brightness"),
            ({"brightness": 250.0}, "brightness"),
        ],
    )
    def test_stage_b_rejections(self, cfg, override, expected_gate):
        m = good_metrics(**override)
        gates = evaluate_stage_b(m, cfg.quality.gates)
        failed = [g.name for g in gates if not g.passed]
        assert failed == [expected_gate]

    def test_negative_roll_is_gated_by_magnitude(self, cfg):
        gates = evaluate_stage_a(good_metrics(roll_deg=-35.0), cfg.quality.gates)
        assert [g.name for g in gates if not g.passed] == ["roll"]

    def test_stage_b_refuses_uncomputed_metrics(self, cfg):
        m = good_metrics(sharpness=None, brightness=None)
        with pytest.raises(ValueError):
            evaluate_stage_b(m, cfg.quality.gates)


class TestScorer:
    def test_score_is_bounded(self, cfg):
        scorer = QualityScorer(cfg.quality)
        for m in (good_metrics(), good_metrics(sharpness=0.0, brightness=55.0, contrast=0.0)):
            assert 0.0 <= scorer.score(m).total <= 1.0

    def test_excellent_frame_scores_high(self, cfg):
        assert QualityScorer(cfg.quality).score(good_metrics()).total > 0.85

    def test_pose_absent_in_phase_1(self, cfg):
        """Phase 2 adds pose. Until then it must not be counted, and the score
        must still span the full [0, 1] range rather than capping at 0.8."""
        score = QualityScorer(cfg.quality).score(good_metrics())
        assert "pose" not in score.components
        assert "pose" not in score.used_weights
        assert sum(score.used_weights.values()) == pytest.approx(0.80)

    def test_weights_renormalize_when_a_component_is_missing(self, cfg):
        """A frame whose pixel metrics were skipped still scores on [0, 1]."""
        scorer = QualityScorer(cfg.quality)
        partial = scorer.score(good_metrics(sharpness=None, brightness=None, contrast=None))
        assert "sharpness" not in partial.components
        assert "illumination" not in partial.components
        assert 0.0 <= partial.total <= 1.0

    def test_sharper_frame_scores_higher(self, cfg):
        scorer = QualityScorer(cfg.quality)
        assert (
            scorer.score(good_metrics(sharpness=200.0)).total
            > scorer.score(good_metrics(sharpness=45.0)).total
        )

    def test_off_center_frame_scores_lower(self, cfg):
        scorer = QualityScorer(cfg.quality)
        assert (
            scorer.score(good_metrics(centering=0.02)).total
            > scorer.score(good_metrics(centering=0.30)).total
        )

    def test_centering_component_never_goes_negative(self, cfg):
        score = QualityScorer(cfg.quality).score(good_metrics(centering=0.99))
        assert score.components["centering"] == 0.0


class TestSelectPrimaryFace:
    def _face(self, x1, y1, x2, y2, score=0.9) -> Face:
        return Face(
            bbox=BBox(x1, y1, x2, y2),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=score,
        )

    def test_returns_none_when_empty(self):
        assert select_primary_face([], 1280, 720) is None

    def test_picks_largest_face(self):
        small = self._face(0, 0, 100, 100)
        big = self._face(400, 200, 800, 600)
        assert select_primary_face([small, big], 1280, 720) is big

    def test_ties_broken_by_distance_to_center(self):
        centered = self._face(540, 260, 740, 460)
        corner = self._face(0, 0, 200, 200)
        assert select_primary_face([corner, centered], 1280, 720) is centered
