"""Core data types shared across the pipeline.

These are deliberately flat and dumb: plain numbers and fixed-shape arrays only.
Every one of them must map 1:1 onto a C++ struct in Phase 6, so no dynamic
attributes, no inheritance tricks, no Python-only conveniences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Landmark indices, matching the SCRFD / ArcFace 5-point convention.
# "left" and "right" are from the viewer's perspective, not the subject's.
LMK_LEFT_EYE = 0
LMK_RIGHT_EYE = 1
LMK_NOSE = 2
LMK_LEFT_MOUTH = 3
LMK_RIGHT_MOUTH = 4


@dataclass(frozen=True)
class BBox:
    """Axis-aligned face box in pixel coordinates of the source frame."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    def clipped_to(self, width: int, height: int) -> BBox:
        """Clip to the frame using half-open bounds.

        x2/y2 clip to width/height, not width-1/height-1, because they are used
        as exclusive numpy slice endpoints. Clipping to width-1 would quietly
        shave the last row and column off every full-frame crop.
        """
        return BBox(
            x1=max(0.0, min(self.x1, float(width))),
            y1=max(0.0, min(self.y1, float(height))),
            x2=max(0.0, min(self.x2, float(width))),
            y2=max(0.0, min(self.y2, float(height))),
        )

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        return int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2))


@dataclass(frozen=True)
class Face:
    """One detected face.

    `landmarks` is a (5, 2) float32 array of (x, y) in source-frame pixels,
    ordered by the LMK_* constants above.
    """

    bbox: BBox
    landmarks: np.ndarray
    det_score: float

    def __post_init__(self) -> None:
        if self.landmarks.shape != (5, 2):
            raise ValueError(f"landmarks must have shape (5, 2), got {self.landmarks.shape}")

    @property
    def interocular(self) -> float:
        """Distance between eye centers, in pixels.

        This is the scale reference for everything that must be size-invariant.
        Using it instead of bbox width matters because bbox width varies with
        yaw (a profile face has a narrow box but the same face), while the eye
        distance degrades more predictably.
        """
        return float(np.linalg.norm(self.landmarks[LMK_RIGHT_EYE] - self.landmarks[LMK_LEFT_EYE]))


@dataclass(frozen=True)
class Frame:
    """One captured frame.

    `timestamp` is in seconds. For live sources it is a monotonic clock reading;
    for file sources it is derived from the frame index and the file's FPS, so
    that replaying a recording produces byte-identical results every time.
    """

    image: np.ndarray  # BGR, (H, W, 3), uint8
    index: int
    timestamp: float

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])
