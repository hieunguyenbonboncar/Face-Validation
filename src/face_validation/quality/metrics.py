"""Per-frame face quality metrics.

Two rules govern everything in this file:

1. **Every metric must be scale-invariant.** A face at 2 m and the same face at
   1 m, both in focus, must score the same. The classic way to get this wrong is
   variance-of-Laplacian on the raw crop: it grows with pixel count, so a closer
   face always looks "sharper" even when it is not. We resize every crop to a
   fixed size before measuring.

2. **Metrics are measured on the face, not the frame.** Brightness and contrast
   come from the face crop; a bright window behind the passenger must not make
   an underexposed face look well lit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from face_validation.types import LMK_LEFT_EYE, LMK_RIGHT_EYE, Face

# Every sharpness measurement happens at this resolution, whatever the source
# face size. The value is arbitrary but must never change without re-tuning
# min_sharpness, since variance-of-Laplacian scales with it.
SHARPNESS_CROP_SIZE = 112


@dataclass
class FaceMetrics:
    """Raw measurements for one face. `None` means "not computed".

    Pixel-level metrics stay None when a cheap gate already rejected the frame,
    so the values are genuinely absent rather than zero.
    """

    # Stage A — cheap, geometry only
    det_score: float
    face_count: int
    face_size_ratio: float
    edge_margin_ratio: float
    centering: float
    roll_deg: float
    motion: float

    # Stage B — pixel work
    sharpness: float | None = None
    brightness: float | None = None
    contrast: float | None = None


def face_size_ratio(face: Face, frame_width: int) -> float:
    """Face box width as a fraction of frame width."""
    return face.bbox.width / max(1.0, float(frame_width))


def edge_margin_ratio(face: Face, frame_width: int, frame_height: int) -> float:
    """Smallest gap between the box and any frame edge, as a fraction of the
    shorter frame dimension. Negative when the face is cut off."""
    b = face.bbox
    margin = min(b.x1, b.y1, frame_width - b.x2, frame_height - b.y2)
    return margin / max(1.0, float(min(frame_width, frame_height)))


def centering(face: Face, frame_width: int, frame_height: int) -> float:
    """Normalized distance from frame center: 0.0 dead center, 1.0 at a corner."""
    dx = (face.bbox.cx - frame_width / 2.0) / max(1.0, frame_width / 2.0)
    dy = (face.bbox.cy - frame_height / 2.0) / max(1.0, frame_height / 2.0)
    return float(math.hypot(dx, dy) / math.sqrt(2.0))


def roll_degrees(face: Face) -> float:
    """In-plane head tilt from the eye line. Positive = tilted clockwise."""
    left = face.landmarks[LMK_LEFT_EYE]
    right = face.landmarks[LMK_RIGHT_EYE]
    return float(math.degrees(math.atan2(right[1] - left[1], right[0] - left[0])))


def crop_face(image: np.ndarray, face: Face, size: int = SHARPNESS_CROP_SIZE) -> np.ndarray | None:
    """Grayscale face crop resized to a fixed square. None if the box is degenerate."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = face.bbox.clipped_to(w, h).as_int_tuple()
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    patch = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    # INTER_AREA both downsamples and upsamples acceptably here, and unlike
    # INTER_LINEAR it does not invent high-frequency detail when enlarging a
    # small face — which would show up as fake sharpness.
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def sharpness(gray_crop: np.ndarray) -> float:
    """Variance of the Laplacian on the size-normalized crop."""
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())


def brightness_contrast(gray_crop: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of luma over the face crop, in 0-255 units."""
    mean, std = cv2.meanStdDev(gray_crop)
    return float(mean[0][0]), float(std[0][0])


class StabilityTracker:
    """Tracks how fast the face is moving between frames.

    Motion is reported in *interocular widths per second*: the mean landmark
    displacement divided by the eye-to-eye distance, divided by elapsed time.
    Dividing by interocular distance makes it independent of how close the
    passenger is; dividing by dt makes it independent of frame rate, so the same
    threshold holds on a 30 FPS laptop and a 20 FPS board.
    """

    # A gap this long means we lost the face and re-acquired it; the apparent
    # jump across that gap is not real motion.
    MAX_GAP_SECONDS = 0.5

    def __init__(self) -> None:
        self._prev_landmarks: np.ndarray | None = None
        self._prev_timestamp: float | None = None

    def reset(self) -> None:
        self._prev_landmarks = None
        self._prev_timestamp = None

    def update(self, face: Face, timestamp: float) -> float:
        """Feed the current face; returns motion for this frame.

        Returns 0.0 for the first frame after a reset — we have nothing to
        compare against, and reporting "unknown" as "moving fast" would reject
        the first good frame of every session.
        """
        landmarks = face.landmarks.astype(np.float32)
        prev_lmk, prev_ts = self._prev_landmarks, self._prev_timestamp
        self._prev_landmarks = landmarks
        self._prev_timestamp = timestamp

        if prev_lmk is None or prev_ts is None:
            return 0.0
        dt = timestamp - prev_ts
        if dt <= 0.0 or dt > self.MAX_GAP_SECONDS:
            return 0.0

        interocular = face.interocular
        if interocular < 1e-3:
            return 0.0

        displacement = float(np.mean(np.linalg.norm(landmarks - prev_lmk, axis=1)))
        return displacement / interocular / dt
