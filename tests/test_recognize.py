"""Tests for live recognition: per-frame recognizer and the tracking + voting."""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import TrackerConfig, load_config
from face_validation.embed.template import FaceTemplate, FaceTemplateVector
from face_validation.recognize.recognizer import FaceRecognizer, RecognizedFace
from face_validation.recognize.tracker import FaceTracker, iou
from face_validation.types import BBox, Face

# ── fakes ────────────────────────────────────────────────────────────────


class FakeDetector:
    """Returns a preset list of faces regardless of the image."""

    def __init__(self, faces: list[Face]):
        self._faces = faces

    def detect(self, image):
        return list(self._faces)


class FakeEmbedder:
    """Always returns a fixed embedding, so a test controls who a face 'is'
    without depending on the aligned crop's pixels (which warping perturbs)."""

    model_name = "fake"
    embedding_dim = 4

    def __init__(self, vec):
        self._vec = np.asarray(vec, dtype=np.float32)

    def embed(self, aligned_face):
        return self._vec.copy()


def make_face(x1, y1, x2, y2, det_score=0.9) -> Face:
    lmk = np.array(
        [
            [x1 + 10, y1 + 10],
            [x2 - 10, y1 + 10],
            [(x1 + x2) / 2, (y1 + y2) / 2],
            [x1 + 15, y2 - 10],
            [x2 - 15, y2 - 10],
        ],
        dtype=np.float32,
    )
    return Face(bbox=BBox(x1, y1, x2, y2), landmarks=lmk, det_score=det_score)


def template(subject: str, vec) -> FaceTemplate:
    return FaceTemplate(
        subject_id=subject,
        model_name="fake",
        embedding_dim=4,
        vectors=[
            FaceTemplateVector(
                angle="front",
                embedding=np.asarray(vec, np.float32),
                quality_score=1.0,
                timestamp_ms=0,
            )
        ],
    )


@pytest.fixture
def rec_cfg():
    return load_config().recognize


# ── recognizer ─────────────────────────────────────────────────────────────


_ALICE = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
_STRANGER = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
_IMAGE = np.full((720, 1280, 3), 100, dtype=np.uint8)


class TestRecognizer:
    def _recognizer(self, rec_cfg, faces, embed_vec, templates):
        return FaceRecognizer(
            rec_cfg,
            FakeDetector(faces),
            FakeEmbedder(embed_vec),
            templates,
            match_min_similarity=0.5,
            match_min_margin=0.0,
        )

    def test_small_face_is_not_attempted(self, rec_cfg):
        # A 20px face in a 1280px frame is below min_face_size_ratio (0.06).
        r = self._recognizer(rec_cfg, [make_face(0, 0, 20, 20)], _ALICE, [])
        result = r.recognize(_IMAGE)
        assert len(result) == 1
        assert result[0].attempted is False
        assert result[0].subject_id is None

    def test_low_confidence_face_is_not_attempted(self, rec_cfg):
        r = self._recognizer(rec_cfg, [make_face(400, 200, 800, 600, det_score=0.3)], _ALICE, [])
        assert r.recognize(_IMAGE)[0].attempted is False

    def test_known_face_is_identified(self, rec_cfg):
        r = self._recognizer(
            rec_cfg, [make_face(400, 200, 800, 600)], _ALICE, [template("alice", _ALICE)]
        )
        result = r.recognize(_IMAGE)[0]
        assert result.attempted is True
        assert result.subject_id == "alice"
        assert result.score == pytest.approx(1.0, abs=1e-5)

    def test_unknown_face_returns_none(self, rec_cfg):
        r = self._recognizer(
            rec_cfg, [make_face(400, 200, 800, 600)], _STRANGER, [template("alice", _ALICE)]
        )
        assert r.recognize(_IMAGE)[0].subject_id is None

    def test_no_templates_means_no_identification(self, rec_cfg):
        r = self._recognizer(rec_cfg, [make_face(400, 200, 800, 600)], _ALICE, [])
        result = r.recognize(_IMAGE)[0]
        assert result.attempted is True  # embedded, but nobody to match against
        assert result.subject_id is None

    def test_multiple_faces_recognized_independently(self, rec_cfg):
        faces = [make_face(100, 100, 400, 400), make_face(800, 100, 1100, 400)]
        r = self._recognizer(
            rec_cfg, faces, _ALICE, [template("alice", _ALICE), template("bob", _STRANGER)]
        )
        results = r.recognize(_IMAGE)
        assert len(results) == 2
        assert all(res.attempted for res in results)
        assert all(res.subject_id == "alice" for res in results)


# ── tracker ────────────────────────────────────────────────────────────────


def recface(x1, y1, x2, y2, subject, *, attempted=True, score=0.9) -> RecognizedFace:
    return RecognizedFace(
        bbox=BBox(x1, y1, x2, y2),
        landmarks=np.zeros((5, 2), dtype=np.float32),
        det_score=0.9,
        attempted=attempted,
        subject_id=subject,
        score=score,
        margin=0.5,
    )


class TestIou:
    def test_identical_boxes(self):
        b = BBox(0, 0, 100, 100)
        assert iou(b, b) == pytest.approx(1.0)

    def test_disjoint_boxes(self):
        assert iou(BBox(0, 0, 10, 10), BBox(100, 100, 110, 110)) == 0.0

    def test_half_overlap(self):
        a = BBox(0, 0, 100, 100)
        b = BBox(50, 0, 150, 100)  # half overlap -> inter 5000, union 15000
        assert iou(a, b) == pytest.approx(1 / 3, abs=1e-6)


class TestTracker:
    def _cfg(self, **kw):
        base = dict(iou_match_threshold=0.3, max_age_frames=3, vote_window=5, min_votes=3)
        base.update(kw)
        return TrackerConfig(**base)

    def test_identity_locks_after_min_votes(self):
        t = FaceTracker(self._cfg(min_votes=3))
        box = (400, 200, 800, 600)
        # First two frames: not yet confirmed.
        out = t.update([recface(*box, "alice")])
        assert out[0].subject_id is None
        out = t.update([recface(*box, "alice")])
        assert out[0].subject_id is None
        # Third matching vote confirms.
        out = t.update([recface(*box, "alice")])
        assert out[0].subject_id == "alice"

    def test_same_face_keeps_track_id(self):
        t = FaceTracker(self._cfg())
        first = t.update([recface(400, 200, 800, 600, "alice")])
        # Slightly moved box, high IoU -> same track.
        second = t.update([recface(410, 205, 810, 605, "alice")])
        assert first[0].track_id == second[0].track_id

    def test_identity_survives_one_unknown_frame(self):
        t = FaceTracker(self._cfg(min_votes=3, vote_window=5))
        box = (400, 200, 800, 600)
        for _ in range(3):
            t.update([recface(*box, "alice")])
        # One frame matches nobody; identity should hold (alice still majority).
        out = t.update([recface(*box, None)])
        assert out[0].subject_id == "alice"

    def test_skipped_frame_does_not_vote(self):
        t = FaceTracker(self._cfg(min_votes=2, vote_window=5))
        box = (400, 200, 800, 600)
        # attempted=False frames must not accumulate votes toward confirmation.
        for _ in range(4):
            t.update([recface(*box, "alice", attempted=False)])
        out = t.update([recface(*box, "alice", attempted=False)])
        assert out[0].subject_id is None

    def test_track_expires_after_max_age(self):
        t = FaceTracker(self._cfg(max_age_frames=2))
        t.update([recface(400, 200, 800, 600, "alice")])
        assert t.active_track_count == 1
        # Three empty frames (> max_age 2) -> track dropped.
        t.update([])
        t.update([])
        t.update([])
        assert t.active_track_count == 0

    def test_two_faces_get_distinct_tracks(self):
        t = FaceTracker(self._cfg())
        out = t.update([recface(100, 100, 300, 300, "alice"), recface(800, 100, 1000, 300, "bob")])
        assert len({tf.track_id for tf in out}) == 2

    def test_wrong_person_minority_does_not_flip_identity(self):
        t = FaceTracker(self._cfg(min_votes=3, vote_window=5))
        box = (400, 200, 800, 600)
        for _ in range(4):
            t.update([recface(*box, "alice")])
        # One stray bob vote; alice still has the majority in the window.
        out = t.update([recface(*box, "bob")])
        assert out[0].subject_id == "alice"
