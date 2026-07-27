"""Lightweight multi-face tracking with identity voting.

Recognition is decided per frame and is noisy: a face on a borderline frame may
match nobody, or briefly match the wrong person. Showing that raw result makes
the name flicker. This tracker links faces across frames by box overlap and
reports, for each track, the identity that has won a majority vote over a short
window — so a name only appears once it has been confirmed several times, and it
does not disappear on a single bad frame.

Association is greedy IoU matching, which is enough when faces do not overlap
much (passengers boarding one at a time). A crowded, heavily-occluded scene would
want a proper tracker (Kalman + Hungarian); that is a deliberate non-goal here.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from face_validation.config import TrackerConfig
from face_validation.recognize.recognizer import RecognizedFace
from face_validation.types import BBox


def iou(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class _Track:
    track_id: int
    bbox: BBox
    landmarks: np.ndarray
    det_score: float
    last_score: float
    votes: deque = field(default_factory=deque)
    misses: int = 0

    def stable_identity(self, min_votes: int) -> str | None:
        """Majority-voted subject over the window, or None if not yet confirmed.

        Votes of None ("seen but unknown") count toward the window length but not
        toward any subject, so a face must be recognized as the *same* person at
        least `min_votes` times before its name locks in.
        """
        counts = Counter(v for v in self.votes if v is not None)
        if not counts:
            return None
        subject, n = counts.most_common(1)[0]
        return subject if n >= min_votes else None


@dataclass(frozen=True)
class TrackedFace:
    track_id: int
    bbox: BBox
    landmarks: np.ndarray
    det_score: float
    subject_id: str | None  # stable, voted identity (None = unknown / not yet confirmed)
    score: float  # most recent match score
    attempted: bool  # whether this frame embedded the face


class FaceTracker:
    def __init__(self, cfg: TrackerConfig) -> None:
        self._cfg = cfg
        self._tracks: dict[int, _Track] = {}
        self._next_id = 0

    @property
    def active_track_count(self) -> int:
        return len(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()

    def update(self, recognized: list[RecognizedFace]) -> list[TrackedFace]:
        """Advance tracking by one frame and return the currently visible faces."""
        matches = self._associate(recognized)
        seen_track_ids: set[int] = set()
        # face_index -> the track it belongs to this frame (matched or new).
        face_track: dict[int, _Track] = {}

        for i, face in enumerate(recognized):
            track_id = matches.get(i)
            if track_id is None:
                track = self._new_track(face)
            else:
                track = self._tracks[track_id]
                track.bbox = face.bbox
                track.landmarks = face.landmarks
                track.det_score = face.det_score
                track.misses = 0
                # Only faces we actually embedded contribute a vote; a skipped
                # (too-small) face neither confirms nor erases the identity.
                if face.attempted:
                    track.votes.append(face.subject_id)
                    track.last_score = face.score
            face_track[i] = track
            seen_track_ids.add(track.track_id)

        # Age tracks not seen this frame; drop the stale ones.
        for track_id in list(self._tracks):
            if track_id not in seen_track_ids:
                self._tracks[track_id].misses += 1
                if self._tracks[track_id].misses > self._cfg.max_age_frames:
                    del self._tracks[track_id]

        return [self._to_tracked(face_track[i], recognized[i]) for i in range(len(recognized))]

    # ── internals ───────────────────────────────────────────────────────

    def _associate(self, recognized: list[RecognizedFace]) -> dict[int, int]:
        """Greedy IoU matching: returns {face_index: track_id}."""
        if not self._tracks or not recognized:
            return {}
        pairs: list[tuple[float, int, int]] = []
        for i, face in enumerate(recognized):
            for track_id, track in self._tracks.items():
                score = iou(face.bbox, track.bbox)
                if score >= self._cfg.iou_match_threshold:
                    pairs.append((score, i, track_id))
        pairs.sort(reverse=True)

        used_faces: set[int] = set()
        used_tracks: set[int] = set()
        matches: dict[int, int] = {}
        for _score, face_idx, track_id in pairs:
            if face_idx in used_faces or track_id in used_tracks:
                continue
            matches[face_idx] = track_id
            used_faces.add(face_idx)
            used_tracks.add(track_id)
        return matches

    def _new_track(self, face: RecognizedFace) -> _Track:
        track = _Track(
            track_id=self._next_id,
            bbox=face.bbox,
            landmarks=face.landmarks,
            det_score=face.det_score,
            last_score=face.score,
            votes=deque(maxlen=self._cfg.vote_window),
        )
        if face.attempted:
            track.votes.append(face.subject_id)
        self._tracks[self._next_id] = track
        self._next_id += 1
        return track

    def _to_tracked(self, track: _Track, face: RecognizedFace) -> TrackedFace:
        return TrackedFace(
            track_id=track.track_id,
            bbox=face.bbox,
            landmarks=face.landmarks,
            det_score=face.det_score,
            subject_id=track.stable_identity(self._cfg.min_votes),
            score=track.last_score,
            attempted=face.attempted,
        )
