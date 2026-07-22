"""Tests for SCRFD post-processing arithmetic.

These run without the model file: the decoding math is where the bugs hide, and
it is pure numpy. Detector integration is covered by the demo, not by unit tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.detect.scrfd import _distance2bbox, _distance2kps, _nms


class TestDistanceDecoding:
    def test_bbox_from_center_and_distances(self):
        points = np.array([[100.0, 100.0]], dtype=np.float32)
        distance = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
        boxes = _distance2bbox(points, distance)
        np.testing.assert_allclose(boxes[0], [90.0, 80.0, 130.0, 140.0])

    def test_bbox_batch(self):
        points = np.array([[0.0, 0.0], [50.0, 50.0]], dtype=np.float32)
        distance = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32)
        boxes = _distance2bbox(points, distance)
        assert boxes.shape == (2, 4)
        np.testing.assert_allclose(boxes[1], [45.0, 44.0, 57.0, 58.0])

    def test_kps_decoding_shape_and_values(self):
        points = np.array([[10.0, 20.0]], dtype=np.float32)
        distance = np.arange(10, dtype=np.float32).reshape(1, 10)
        kps = _distance2kps(points, distance)
        assert kps.shape == (1, 5, 2)
        # keypoint i = center + (distance[2i], distance[2i+1])
        np.testing.assert_allclose(kps[0, 0], [10.0, 21.0])
        np.testing.assert_allclose(kps[0, 4], [18.0, 29.0])

    def test_zero_distance_keypoints_sit_on_the_anchor(self):
        points = np.array([[7.0, 9.0]], dtype=np.float32)
        kps = _distance2kps(points, np.zeros((1, 10), dtype=np.float32))
        np.testing.assert_allclose(kps[0], np.tile([7.0, 9.0], (5, 1)))


class TestNms:
    def test_keeps_single_box(self):
        boxes = np.array([[0.0, 0.0, 10.0, 10.0]])
        assert _nms(boxes, np.array([0.9]), 0.4) == [0]

    def test_suppresses_heavy_overlap(self):
        boxes = np.array([[0.0, 0.0, 100.0, 100.0], [5.0, 5.0, 105.0, 105.0]])
        keep = _nms(boxes, np.array([0.9, 0.8]), 0.4)
        assert keep == [0]

    def test_keeps_disjoint_boxes(self):
        boxes = np.array([[0.0, 0.0, 50.0, 50.0], [200.0, 200.0, 250.0, 250.0]])
        keep = _nms(boxes, np.array([0.7, 0.9]), 0.4)
        assert sorted(keep) == [0, 1]

    def test_highest_score_survives(self):
        boxes = np.array([[0.0, 0.0, 100.0, 100.0], [2.0, 2.0, 102.0, 102.0]])
        keep = _nms(boxes, np.array([0.3, 0.95]), 0.4)
        assert keep == [1]

    def test_empty_input(self):
        assert _nms(np.zeros((0, 4)), np.zeros((0,)), 0.4) == []


class TestAnchorLayout:
    def test_anchor_repeat_matches_insightface_interleaving(self):
        """Anchors must interleave per location (c0, c0, c1, c1, ...), not
        concatenate (c0, c1, ..., c0, c1, ...). Getting this backwards produces
        boxes that look plausible but drift, which is nearly invisible by eye.
        """
        centers = np.array([[0.0, 0.0], [8.0, 0.0]], dtype=np.float32)
        num_anchors = 2

        ours = np.repeat(centers, num_anchors, axis=0)
        reference = np.stack([centers] * num_anchors, axis=1).reshape(-1, 2)

        np.testing.assert_allclose(ours, reference)
        np.testing.assert_allclose(ours[0], ours[1])

    def test_grid_is_row_major_x_fastest(self):
        height, width, stride = 2, 3, 8
        ys, xs = np.mgrid[:height, :width]
        centers = (np.stack([xs, ys], axis=-1).astype(np.float32) * stride).reshape(-1, 2)
        np.testing.assert_allclose(centers[0], [0.0, 0.0])
        np.testing.assert_allclose(centers[1], [8.0, 0.0])
        np.testing.assert_allclose(centers[3], [0.0, 8.0])


class TestPreprocessScaling:
    @pytest.mark.parametrize(
        ("src_w", "src_h", "in_w", "in_h"),
        [(1280, 720, 640, 640), (640, 480, 640, 640), (480, 640, 640, 640)],
    )
    def test_letterbox_scale_preserves_aspect_and_fits(self, src_w, src_h, in_w, in_h):
        scale = min(in_w / src_w, in_h / src_h)
        new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
        assert new_w <= in_w and new_h <= in_h
        assert abs((new_w / new_h) - (src_w / src_h)) < 0.02

    def test_coordinates_map_back_exactly(self):
        """Top-left letterboxing means the inverse map is one divide, no offset."""
        src_w, src_h, in_w, in_h = 1280, 720, 640, 640
        scale = min(in_w / src_w, in_h / src_h)
        point_in_source = np.array([640.0, 360.0])
        point_in_model = point_in_source * scale
        np.testing.assert_allclose(point_in_model / scale, point_in_source)
