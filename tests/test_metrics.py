"""Tests for the quality metrics.

The scale-invariance tests here are the executable form of the Phase 1 DoD:
"no metric may be skewed by face size". They are the reason this file exists.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from face_validation.quality import metrics as mx
from face_validation.types import BBox, Face


def make_face_image(size: int, *, blur: float = 0.0, seed: int = 0) -> np.ndarray:
    """A synthetic textured patch. Texture matters: a flat gray square has zero
    Laplacian variance at every scale, which would make the test pass vacuously.
    """
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, size=(32, 32), dtype=np.uint8)
    img = cv2.resize(base, (size, size), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if blur > 0:
        k = int(blur) * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), blur)
    return img


def face_covering(image: np.ndarray) -> Face:
    h, w = image.shape[:2]
    # Landmarks roughly where they would sit on a real face in this box.
    lmk = np.array(
        [
            [w * 0.35, h * 0.40],
            [w * 0.65, h * 0.40],
            [w * 0.50, h * 0.58],
            [w * 0.38, h * 0.75],
            [w * 0.62, h * 0.75],
        ],
        dtype=np.float32,
    )
    return Face(bbox=BBox(0, 0, float(w), float(h)), landmarks=lmk, det_score=0.9)


class TestSharpnessScaleInvariance:
    def test_same_content_different_size_gives_similar_sharpness(self):
        """The core Phase 1 guarantee.

        The same pattern rendered large and small must score comparably. Without
        the fixed-size crop in metrics.crop_face, the large version would score
        many times higher purely from having more pixels.
        """
        small = make_face_image(120)
        large = make_face_image(480)

        s_small = mx.sharpness(mx.crop_face(small, face_covering(small)))
        s_large = mx.sharpness(mx.crop_face(large, face_covering(large)))

        ratio = max(s_small, s_large) / max(1e-6, min(s_small, s_large))
        assert ratio < 2.0, f"sharpness varies {ratio:.1f}x with size: {s_small=} {s_large=}"

    def test_blur_reduces_sharpness(self):
        sharp = make_face_image(240, blur=0.0)
        blurry = make_face_image(240, blur=4.0)

        s_sharp = mx.sharpness(mx.crop_face(sharp, face_covering(sharp)))
        s_blurry = mx.sharpness(mx.crop_face(blurry, face_covering(blurry)))

        assert s_blurry < s_sharp * 0.5

    def test_blur_ordering_holds_across_sizes(self):
        """A blurry close-up must not out-score a sharp distant face."""
        sharp_far = make_face_image(120, blur=0.0)
        blurry_near = make_face_image(480, blur=5.0)

        s_far = mx.sharpness(mx.crop_face(sharp_far, face_covering(sharp_far)))
        s_near = mx.sharpness(mx.crop_face(blurry_near, face_covering(blurry_near)))

        assert s_far > s_near


class TestBrightnessContrast:
    def test_measured_on_face_not_background(self):
        """A blown-out background must not lift a dark face's brightness."""
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        frame[:, :] = 255  # bright background
        frame[150:250, 150:250] = 40  # dark face region

        face = Face(
            bbox=BBox(150, 150, 250, 250),
            landmarks=np.array(
                [[175, 190], [225, 190], [200, 210], [180, 230], [220, 230]], dtype=np.float32
            ),
            det_score=0.9,
        )
        crop = mx.crop_face(frame, face)
        brightness, _ = mx.brightness_contrast(crop)
        assert brightness < 60.0

    def test_uniform_patch_has_zero_contrast(self):
        frame = np.full((200, 200, 3), 128, dtype=np.uint8)
        crop = mx.crop_face(frame, face_covering(frame))
        _, contrast = mx.brightness_contrast(crop)
        assert contrast < 1.0


class TestGeometryMetrics:
    def test_centering_zero_at_frame_center(self):
        face = Face(
            bbox=BBox(440, 260, 840, 460),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=0.9,
        )
        assert mx.centering(face, 1280, 720) == pytest.approx(0.0, abs=1e-6)

    def test_centering_grows_toward_corner(self):
        corner = Face(
            bbox=BBox(0, 0, 200, 200),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=0.9,
        )
        assert mx.centering(corner, 1280, 720) > 0.6

    def test_edge_margin_negative_when_face_is_cut_off(self):
        face = Face(
            bbox=BBox(-30, 100, 200, 400),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=0.9,
        )
        assert mx.edge_margin_ratio(face, 1280, 720) < 0.0

    def test_roll_is_zero_for_level_eyes(self):
        lmk = np.array(
            [[100, 200], [200, 200], [150, 250], [110, 300], [190, 300]], dtype=np.float32
        )
        face = Face(bbox=BBox(80, 150, 220, 330), landmarks=lmk, det_score=0.9)
        assert mx.roll_degrees(face) == pytest.approx(0.0, abs=1e-6)

    def test_roll_sign_and_magnitude(self):
        # Right eye 100px lower than the left -> 45 degrees.
        lmk = np.array(
            [[100, 200], [200, 300], [150, 250], [110, 300], [190, 300]], dtype=np.float32
        )
        face = Face(bbox=BBox(80, 150, 220, 330), landmarks=lmk, det_score=0.9)
        assert mx.roll_degrees(face) == pytest.approx(45.0, abs=1e-3)


class TestStabilityTracker:
    def _face_at(self, offset: float) -> Face:
        lmk = np.array(
            [[100, 200], [200, 200], [150, 250], [110, 300], [190, 300]], dtype=np.float32
        )
        lmk = lmk + np.array([offset, 0.0], dtype=np.float32)
        return Face(bbox=BBox(80, 150, 220, 330), landmarks=lmk, det_score=0.9)

    def test_first_frame_reports_no_motion(self):
        tracker = mx.StabilityTracker()
        assert tracker.update(self._face_at(0.0), 0.0) == 0.0

    def test_still_face_reports_zero(self):
        tracker = mx.StabilityTracker()
        tracker.update(self._face_at(0.0), 0.0)
        assert tracker.update(self._face_at(0.0), 0.033) == pytest.approx(0.0, abs=1e-9)

    def test_motion_is_independent_of_frame_rate(self):
        """The same physical speed must give the same number at 30 and 60 FPS.

        This is what lets one threshold hold on both a laptop and the board.
        """
        # Interocular distance is 100 px. Moving 50 px in 1 s = 0.5 iod/s.
        slow = mx.StabilityTracker()
        slow.update(self._face_at(0.0), 0.0)
        at_30fps = slow.update(self._face_at(50.0 / 30.0), 1.0 / 30.0)

        fast = mx.StabilityTracker()
        fast.update(self._face_at(0.0), 0.0)
        at_60fps = fast.update(self._face_at(50.0 / 60.0), 1.0 / 60.0)

        # Tolerance is float32-scale: landmarks are stored as float32, so the
        # displacement carries ~1e-7 relative error before the division.
        assert at_30fps == pytest.approx(0.5, rel=1e-5)
        assert at_60fps == pytest.approx(at_30fps, rel=1e-5)

    def test_motion_is_independent_of_distance_to_camera(self):
        """Moving one head-width takes the same value near or far."""

        def face(scale: float, dx: float) -> Face:
            lmk = np.array(
                [[100, 200], [200, 200], [150, 250], [110, 300], [190, 300]], dtype=np.float32
            )
            lmk = lmk * scale + np.array([dx, 0.0], dtype=np.float32)
            return Face(bbox=BBox(80, 150, 220, 330), landmarks=lmk, det_score=0.9)

        near = mx.StabilityTracker()
        near.update(face(2.0, 0.0), 0.0)
        near_motion = near.update(face(2.0, 200.0), 0.1)  # 200px / 200px iod

        far = mx.StabilityTracker()
        far.update(face(1.0, 0.0), 0.0)
        far_motion = far.update(face(1.0, 100.0), 0.1)  # 100px / 100px iod

        assert near_motion == pytest.approx(far_motion, rel=1e-6)

    def test_long_gap_is_not_treated_as_motion(self):
        """Re-acquiring the face after a dropout must not read as a huge jump."""
        tracker = mx.StabilityTracker()
        tracker.update(self._face_at(0.0), 0.0)
        assert tracker.update(self._face_at(500.0), 5.0) == 0.0

    def test_reset_clears_baseline(self):
        tracker = mx.StabilityTracker()
        tracker.update(self._face_at(0.0), 0.0)
        tracker.reset()
        assert tracker.update(self._face_at(500.0), 0.033) == 0.0


class TestCropFace:
    def test_returns_none_for_degenerate_box(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        face = Face(
            bbox=BBox(10, 10, 12, 12),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=0.9,
        )
        assert mx.crop_face(frame, face) is None

    def test_full_frame_box_keeps_every_pixel(self):
        """Half-open clipping: a box covering the whole frame must not lose the
        last row and column to an off-by-one."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[99, 99] = 255  # only the very last pixel is bright
        face = Face(
            bbox=BBox(0, 0, 100, 100),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=0.9,
        )
        crop = mx.crop_face(frame, face)
        assert crop is not None
        assert crop.max() > 0, "last row/column was clipped away"

    def test_handles_box_extending_past_frame_edge(self):
        frame = np.full((100, 100, 3), 128, dtype=np.uint8)
        face = Face(
            bbox=BBox(60, 60, 300, 300),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            det_score=0.9,
        )
        crop = mx.crop_face(frame, face)
        assert crop is not None
        assert crop.shape == (mx.SHARPNESS_CROP_SIZE, mx.SHARPNESS_CROP_SIZE)
