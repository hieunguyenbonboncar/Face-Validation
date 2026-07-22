"""Tests for the face-placement guide geometry and alignment classification."""

from __future__ import annotations

import math

import pytest

from face_validation.config import GuideConfig, load_config
from face_validation.enroll.guide import GuideRegion, GuideState, evaluate_alignment
from face_validation.types import BBox

W, H = 1280, 720


@pytest.fixture(scope="module")
def guide_cfg():
    cfg = load_config().guide
    assert cfg is not None
    return cfg


def centered_bbox(fill: float, region: GuideRegion) -> BBox:
    """A square face box centered on the guide, sized to a given fill ratio."""
    side = fill * region.min_diameter
    return BBox(
        x1=region.cx - side / 2,
        y1=region.cy - side / 2,
        x2=region.cx + side / 2,
        y2=region.cy + side / 2,
    )


class TestGuideRegion:
    def test_equal_radii_render_as_true_circle_in_pixels(self):
        cfg = GuideConfig(
            enabled=True,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.2,
            radius_y=0.2,
            fill_min=0.5,
            fill_max=1.0,
            center_tolerance=0.1,
        )
        region = GuideRegion.for_frame(cfg, W, H)
        # Both radii scale off the shorter dimension, so they are equal in px
        # even on a 16:9 frame.
        assert region.rx == pytest.approx(region.ry)
        assert region.rx == pytest.approx(0.2 * H)

    def test_center_maps_to_pixels(self, guide_cfg):
        region = GuideRegion.for_frame(guide_cfg, W, H)
        assert region.cx == pytest.approx(guide_cfg.center_x * W)
        assert region.cy == pytest.approx(guide_cfg.center_y * H)


class TestAlignmentStates:
    def test_no_face_is_no_face(self, guide_cfg):
        region = GuideRegion.for_frame(guide_cfg, W, H)
        a = evaluate_alignment(None, region, guide_cfg, W, H)
        assert a.state == GuideState.NO_FACE
        assert not a.aligned
        assert a.center_offset == math.inf

    def test_well_placed_face_is_aligned(self, guide_cfg):
        region = GuideRegion.for_frame(guide_cfg, W, H)
        mid = 0.5 * (guide_cfg.fill_min + guide_cfg.fill_max)
        a = evaluate_alignment(centered_bbox(mid, region), region, guide_cfg, W, H)
        assert a.state == GuideState.ALIGNED
        assert a.aligned

    def test_small_face_reads_too_far(self, guide_cfg):
        region = GuideRegion.for_frame(guide_cfg, W, H)
        a = evaluate_alignment(
            centered_bbox(guide_cfg.fill_min * 0.5, region), region, guide_cfg, W, H
        )
        assert a.state == GuideState.TOO_FAR

    def test_large_face_reads_too_close(self, guide_cfg):
        region = GuideRegion.for_frame(guide_cfg, W, H)
        a = evaluate_alignment(
            centered_bbox(guide_cfg.fill_max * 1.5, region), region, guide_cfg, W, H
        )
        assert a.state == GuideState.TOO_CLOSE

    def test_offset_face_reads_off_center_even_if_well_sized(self, guide_cfg):
        region = GuideRegion.for_frame(guide_cfg, W, H)
        mid = 0.5 * (guide_cfg.fill_min + guide_cfg.fill_max)
        box = centered_bbox(mid, region)
        # Shove it far to the right; size stays valid but placement is wrong.
        shifted = BBox(box.x1 + 400, box.y1, box.x2 + 400, box.y2)
        a = evaluate_alignment(shifted, region, guide_cfg, W, H)
        assert a.state == GuideState.OFF_CENTER

    def test_centering_is_checked_before_distance(self, guide_cfg):
        """A face that is both off-center and too small must report OFF_CENTER:
        you position before you adjust distance."""
        region = GuideRegion.for_frame(guide_cfg, W, H)
        small = centered_bbox(guide_cfg.fill_min * 0.5, region)
        shifted = BBox(small.x1 + 400, small.y1, small.x2 + 400, small.y2)
        a = evaluate_alignment(shifted, region, guide_cfg, W, H)
        assert a.state == GuideState.OFF_CENTER

    def test_wide_yawed_box_uses_min_side_for_fill(self, guide_cfg):
        """A wide (profile) box must not be judged 'closer' just because it is
        wide; fill uses the smaller side."""
        region = GuideRegion.for_frame(guide_cfg, W, H)
        mid = 0.5 * (guide_cfg.fill_min + guide_cfg.fill_max)
        box = centered_bbox(mid, region)
        # Double the width only. min side (height) is unchanged, so still aligned.
        wide = BBox(box.x1 - box.width / 2, box.y1, box.x2 + box.width / 2, box.y2)
        a = evaluate_alignment(wide, region, guide_cfg, W, H)
        assert a.state == GuideState.ALIGNED


class TestHints:
    def test_every_state_has_a_hint(self):
        for state in GuideState:
            assert isinstance(state.hint, str) and state.hint
