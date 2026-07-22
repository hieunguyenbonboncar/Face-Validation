"""Tests for head-pose estimation and smoothing.

The round-trip test is the anchor: it fixes the sign convention deterministically
by projecting a model rotated by a known angle and asserting the estimator
recovers it. If someone changes the model points or the axis signs and breaks the
documented convention, this test fails immediately — long before anyone notices
the guidance telling people to turn the wrong way.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from face_validation.config import load_config
from face_validation.pose.estimator import PoseAngles, PoseEstimator, PoseSmoother, _normalize_angle
from face_validation.types import BBox, Face

W, H = 1280, 720


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def project_pose(model: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Project the 3D model rotated by (yaw, pitch, roll) into image landmarks.

    This mirrors the physical setup the estimator assumes: model with Y up,
    camera with Y down, focal length = image width. It defines the ground-truth
    convention the estimator's axis_signs are calibrated against.
    """
    focal = float(W)
    k = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], dtype=np.float64)
    r = _rz(np.radians(roll)) @ _ry(np.radians(yaw)) @ _rx(np.radians(pitch))
    pts = (r @ model.T).T
    pts = pts * np.array([1, -1, 1])  # Y-up model -> Y-down camera
    pts = pts + np.array([0, 0, 600.0])
    proj = (k @ pts.T).T
    return (proj[:, :2] / proj[:, 2:3]).astype(np.float32)


def face_from_pose(model, yaw, pitch, roll) -> Face:
    lmk = project_pose(model, yaw, pitch, roll)
    return Face(bbox=BBox(0, 0, 100, 100), landmarks=lmk, det_score=0.9)


class TestNormalizeAngle:
    def test_folds_into_range(self):
        assert _normalize_angle(0.0) == pytest.approx(0.0)
        assert _normalize_angle(179.0) == pytest.approx(-1.0)
        assert _normalize_angle(-179.0) == pytest.approx(1.0)
        assert _normalize_angle(90.0) == pytest.approx(90.0)

    def test_result_always_in_range(self):
        for deg in range(-360, 361, 7):
            out = _normalize_angle(float(deg))
            assert -90.0 < out <= 90.0


class TestRoundTrip:
    """Estimator must recover the pose used to generate the landmarks."""

    def test_frontal_is_zero(self, cfg):
        est = PoseEstimator(cfg.pose)
        pose = est.estimate(face_from_pose(cfg.pose.model_points, 0, 0, 0), W, H)
        assert pose is not None
        assert abs(pose.yaw) < 1.0
        assert abs(pose.pitch) < 1.0
        assert abs(pose.roll) < 1.0

    @pytest.mark.parametrize("yaw", [-25, -15, 15, 25])
    def test_yaw_sign_and_magnitude(self, cfg, yaw):
        est = PoseEstimator(cfg.pose)
        pose = est.estimate(face_from_pose(cfg.pose.model_points, yaw, 0, 0), W, H)
        assert pose is not None
        # Sign must match (turning right stays positive), magnitude within a few
        # degrees given the uncalibrated-focal approximation.
        assert np.sign(pose.yaw) == np.sign(yaw)
        assert abs(pose.yaw - yaw) < 4.0

    @pytest.mark.parametrize("pitch", [-20, -12, 12, 20])
    def test_pitch_sign_and_magnitude(self, cfg, pitch):
        est = PoseEstimator(cfg.pose)
        pose = est.estimate(face_from_pose(cfg.pose.model_points, 0, pitch, 0), W, H)
        assert pose is not None
        assert np.sign(pose.pitch) == np.sign(pitch)
        assert abs(pose.pitch - pitch) < 4.0

    @pytest.mark.parametrize("roll", [-15, 15])
    def test_roll_magnitude(self, cfg, roll):
        # Only magnitude is asserted here. The roll SIGN authority is
        # metrics.roll_degrees (image-based), verified in
        # test_pose_roll_agrees_with_metrics_roll_sign — the synthetic
        # generator's roll convention is arbitrary and not the reference.
        est = PoseEstimator(cfg.pose)
        pose = est.estimate(face_from_pose(cfg.pose.model_points, 0, 0, roll), W, H)
        assert pose is not None
        assert abs(abs(pose.roll) - abs(roll)) < 3.0

    def test_pose_roll_agrees_with_metrics_roll_sign(self, cfg):
        """Pose roll and the independent metrics.roll_degrees must agree in sign,
        or the two roll readouts in the UI would contradict each other. This is
        the authority for the roll axis sign — built from landmarks where the
        viewer's-right eye is physically lower (metrics roll > 0)."""
        from face_validation.quality.metrics import roll_degrees

        lmk = np.array(
            [[500, 300], [700, 340], [600, 400], [520, 470], [680, 500]], dtype=np.float32
        )
        face = Face(bbox=BBox(450, 250, 750, 550), landmarks=lmk, det_score=0.9)
        pose = PoseEstimator(cfg.pose).estimate(face, W, H)
        assert pose is not None
        assert roll_degrees(face) > 0  # sanity: right eye lower
        assert np.sign(pose.roll) == np.sign(roll_degrees(face))


class TestPoseSmootherMedian:
    def _pose(self, yaw: float) -> PoseAngles:
        return PoseAngles(yaw=yaw, pitch=0.0, roll=0.0)

    def test_median_rejects_single_outlier(self, cfg):
        sm = PoseSmoother(cfg.pose)  # default method = median, window = 5
        for i, yaw in enumerate([10.0, 10.0, 90.0, 10.0, 10.0]):
            out = sm.update(self._pose(yaw), i / 30.0)
        # The lone 90-degree spike must not move the median off 10.
        assert out.yaw == pytest.approx(10.0)

    def test_window_is_bounded(self, cfg):
        sm = PoseSmoother(cfg.pose)
        for i in range(20):
            sm.update(self._pose(float(i)), i / 30.0)
        # After many frames, median reflects only the last `window` samples.
        out = sm.update(self._pose(19.0), 20 / 30.0)
        assert out.yaw > 15.0

    def test_reset_after_long_gap(self, cfg):
        sm = PoseSmoother(cfg.pose)
        for i in range(5):
            sm.update(self._pose(30.0), i / 30.0)
        # A long gap should discard the old track; the first post-gap sample
        # must not be blended with the stale 30-degree history.
        out = sm.update(self._pose(-30.0), 10.0)
        assert out.yaw == pytest.approx(-30.0)


class TestPoseSmootherEma:
    def _ema_cfg(self, cfg):
        import dataclasses

        return dataclasses.replace(cfg.pose, smoothing_method="ema", smoothing_ema_alpha=0.5)

    def test_ema_converges_toward_input(self, cfg):
        sm = PoseSmoother(self._ema_cfg(cfg))
        sm.update(PoseAngles(0.0, 0.0, 0.0), 0.0)
        out = sm.update(PoseAngles(10.0, 0.0, 0.0), 1 / 30.0)
        # alpha 0.5: halfway between 0 and 10.
        assert out.yaw == pytest.approx(5.0)

    def test_ema_first_sample_passes_through(self, cfg):
        sm = PoseSmoother(self._ema_cfg(cfg))
        out = sm.update(PoseAngles(7.0, -3.0, 2.0), 0.0)
        assert out.yaw == pytest.approx(7.0)


class TestRealImagePose:
    """A real frontal photo should read as roughly frontal — a sanity check that
    the synthetic round-trip is not just self-consistent nonsense."""

    def test_lena_pose_is_plausible(self, cfg):
        import glob
        import os

        pattern = os.path.join(os.environ.get("TEMP", "/tmp"), "claude", "fv_testimg", "lena.jpg")
        matches = glob.glob(pattern)
        if not matches:
            pytest.skip("sample image not available")
        img = cv2.imread(matches[0])
        from face_validation.detect.scrfd import ScrfdDetector

        det = ScrfdDetector(cfg.detector, cfg.resolve_path(cfg.detector.model_path))
        faces = det.detect(img)
        assert faces, "no face detected in sample"
        pose = PoseEstimator(cfg.pose).estimate(faces[0], img.shape[1], img.shape[0])
        assert pose is not None
        # Lena's head is turned ~35 deg to one side. The bound only proves pose
        # is not wildly broken (e.g. not near 180); it is a sanity check that the
        # synthetic round-trip is not merely self-consistent nonsense.
        assert abs(pose.yaw) < 45.0
        assert abs(pose.pitch) < 30.0
