"""Per-frame multi-face recognition against the enrolled templates.

The counterpart to enrollment: enrollment builds one person's template from a
cooperative capture; recognition looks at whoever is in front of the camera —
possibly several people at once — and asks "who is each of these?".

Two differences from the enrollment path drive the design:

* **Many faces, not one.** There is no `max_faces == 1` gate and no primary-face
  selection; every detected face is recognized independently.
* **Templates load once, not per query.** `store.match()` deserializes the whole
  database on every call, which is fine for an occasional API query but ruinous
  at 20 FPS. The recognizer snapshots the templates into memory at construction
  and matches against that list; `reload()` refreshes it after new enrollments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from face_validation.config import RecognizeConfig
from face_validation.embed.align import align_face
from face_validation.embed.template import FaceTemplate, match_templates
from face_validation.types import BBox, Face


@dataclass(frozen=True)
class RecognizedFace:
    """One detected face and its identity for this frame."""

    bbox: BBox
    landmarks: np.ndarray
    det_score: float
    attempted: bool  # False when the face was too small / low-confidence to embed
    subject_id: str | None  # None when unknown or not attempted
    score: float
    margin: float

    @property
    def identified(self) -> bool:
        return self.subject_id is not None


class FaceRecognizer:
    """Recognizes every face in a frame. Detector, embedder and templates are
    injected so the whole thing is testable with fakes and no camera."""

    def __init__(
        self,
        cfg: RecognizeConfig,
        detector,
        embedder,
        templates: list[FaceTemplate],
        *,
        match_min_similarity: float,
        match_min_margin: float,
    ) -> None:
        self._cfg = cfg
        self._detector = detector
        self._embedder = embedder
        self._templates = list(templates)
        self._min_similarity = match_min_similarity
        self._min_margin = match_min_margin

    def set_templates(self, templates: list[FaceTemplate]) -> None:
        self._templates = list(templates)

    @property
    def template_count(self) -> int:
        return len(self._templates)

    def recognize(self, image: np.ndarray) -> list[RecognizedFace]:
        faces: list[Face] = self._detector.detect(image)
        frame_width = image.shape[1]
        return [self._recognize_one(image, face, frame_width) for face in faces]

    def detect_only(self, image: np.ndarray) -> list[RecognizedFace]:
        """Detect faces without embedding them (attempted=False).

        Used on throttled frames: the tracker still follows the boxes and holds
        each track's already-voted identity, but the expensive embedding is
        skipped. Faces come back present-but-unrecognized-this-frame.
        """
        faces: list[Face] = self._detector.detect(image)
        return [
            RecognizedFace(
                bbox=face.bbox,
                landmarks=face.landmarks,
                det_score=face.det_score,
                attempted=False,
                subject_id=None,
                score=0.0,
                margin=0.0,
            )
            for face in faces
        ]

    def _recognize_one(self, image: np.ndarray, face: Face, frame_width: int) -> RecognizedFace:
        size_ratio = face.bbox.width / max(1.0, float(frame_width))
        # Cheap geometry gate first: a tiny or low-confidence face yields a
        # garbage embedding that can spuriously match someone. Skip embedding it
        # entirely and report it as present-but-unrecognized.
        if face.det_score < self._cfg.min_det_score or size_ratio < self._cfg.min_face_size_ratio:
            return RecognizedFace(
                bbox=face.bbox,
                landmarks=face.landmarks,
                det_score=face.det_score,
                attempted=False,
                subject_id=None,
                score=0.0,
                margin=0.0,
            )

        embedding = self._embedder.embed(align_face(image, face.landmarks))
        match = match_templates(
            embedding,
            self._templates,
            min_similarity=self._min_similarity,
            min_margin=self._min_margin,
        )
        return RecognizedFace(
            bbox=face.bbox,
            landmarks=face.landmarks,
            det_score=face.det_score,
            attempted=True,
            subject_id=match.subject_id,  # None when below threshold/margin
            score=match.score,
            margin=match.margin,
        )
