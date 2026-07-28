"""Live recognition engine: recognizer + tracker + frame throttle.

One `process(frame)` call per camera frame returns the currently visible faces
with their stable identities — everything the UI needs. This is the recognition
counterpart to `EnrollSession`, and like it, it holds all the state and the UI
holds none.
"""

from __future__ import annotations

from face_validation.recognize.recognizer import FaceRecognizer
from face_validation.recognize.tracker import FaceTracker, TrackedFace


class RecognitionEngine:
    def __init__(self, recognizer: FaceRecognizer, tracker: FaceTracker, recognize_every_n: int):
        self._recognizer = recognizer
        self._tracker = tracker
        self._every_n = max(1, recognize_every_n)
        self._frame_no = 0

    @property
    def recognizer(self) -> FaceRecognizer:
        return self._recognizer

    def reload_templates(self, templates) -> None:
        """Refresh the enrolled templates the recognizer matches against, after
        a new enrollment. The tracker's in-flight identities are left alone."""
        self._recognizer.set_templates(templates)

    def reset(self) -> None:
        """Drop all tracking state and restart the frame counter. Call when a new
        scanning session begins (e.g. switching from check-in to check-out) so
        stale tracks from the previous session cannot carry identities over."""
        self._tracker.reset()
        self._frame_no = 0

    def process(self, image) -> list[TrackedFace]:
        self._frame_no += 1
        # Embed on every Nth frame; on the others just track the boxes so the
        # display stays smooth without paying for embedding each frame.
        if self._frame_no % self._every_n == 0:
            recognized = self._recognizer.recognize(image)
        else:
            recognized = self._recognizer.detect_only(image)
        return self._tracker.update(recognized)


def build_recognition_engine(cfg) -> RecognitionEngine:
    """Construct a live recognition engine from an AppConfig.

    Loads the enrolled templates into memory once (the recognizer matches
    against that snapshot, never re-querying the store per frame).
    """
    from face_validation.detect.scrfd import ScrfdDetector
    from face_validation.embed.onnx_embedder import build_embedder
    from face_validation.store import open_store

    detector = ScrfdDetector(cfg.detector, cfg.resolve_path(cfg.detector.model_path))
    embedder = build_embedder(cfg)
    with open_store(cfg) as store:
        templates = store.all()

    recognizer = FaceRecognizer(
        cfg.recognize,
        detector,
        embedder,
        templates,
        match_min_similarity=cfg.embed.match_min_similarity,
        match_min_margin=cfg.embed.match_min_margin,
    )
    tracker = FaceTracker(cfg.recognize.tracker)
    return RecognitionEngine(recognizer, tracker, cfg.recognize.recognize_every_n)
