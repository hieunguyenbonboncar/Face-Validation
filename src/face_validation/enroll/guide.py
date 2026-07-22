"""The face-placement guide: the on-screen oval the passenger centers into.

Two things live here, both pure geometry:

* `GuideRegion` — the target oval in pixel coordinates for a given frame size.
* `evaluate_alignment` — how well a face sits in it, as a small state plus a
  human hint ("move closer", "center your face").

Why this is not just a drawing: the guide is the concrete form of the ALIGNING
state in PROJECT.md §6. Phase 2 uses the result only to colour the overlay and
show a hint. Phase 3 promotes the same computation into a real gate that must
pass before capture starts. Keeping the geometry here — not in the UI — is what
lets that promotion happen without moving code across the UI boundary.

Note the metrics themselves (sharpness, motion, ...) are already position- and
scale-invariant, so the guide does not make any *downstream* calculation
simpler. Its value is UX: a consistent framing gives steadier pose estimates and
even lighting, and tells the passenger what to do — like the Face ID ring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from face_validation.config import GuideConfig
from face_validation.types import BBox


class GuideState(Enum):
    NO_FACE = "no_face"
    OFF_CENTER = "off_center"
    TOO_FAR = "too_far"  # face too small in the guide -> move closer
    TOO_CLOSE = "too_close"  # face too large -> move back
    ALIGNED = "aligned"

    @property
    def hint(self) -> str:
        return {
            GuideState.NO_FACE: "Show your face",
            GuideState.OFF_CENTER: "Center your face",
            GuideState.TOO_FAR: "Move closer",
            GuideState.TOO_CLOSE: "Move back",
            GuideState.ALIGNED: "Hold still",
        }[self]


@dataclass(frozen=True)
class GuideAlignment:
    state: GuideState
    center_offset: float  # face-center distance from guide center, fraction of min(frame)
    fill: float  # face min side / guide min diameter

    @property
    def aligned(self) -> bool:
        return self.state == GuideState.ALIGNED


@dataclass(frozen=True)
class GuideRegion:
    """The guide oval in pixels for one frame size."""

    cx: float
    cy: float
    rx: float
    ry: float

    @staticmethod
    def for_frame(cfg: GuideConfig, width: int, height: int) -> GuideRegion:
        short = float(min(width, height))
        return GuideRegion(
            cx=cfg.center_x * width,
            cy=cfg.center_y * height,
            rx=cfg.radius_x * short,
            ry=cfg.radius_y * short,
        )

    @property
    def min_diameter(self) -> float:
        return 2.0 * min(self.rx, self.ry)


def evaluate_alignment(
    face_bbox: BBox | None,
    region: GuideRegion,
    cfg: GuideConfig,
    width: int,
    height: int,
) -> GuideAlignment:
    """Classify how a face sits relative to the guide.

    Order of checks is deliberate: centering first (a face in the wrong place is
    off-center regardless of size), then distance. This mirrors how a person
    reads the hint — you position, then you adjust distance.
    """
    if face_bbox is None:
        return GuideAlignment(GuideState.NO_FACE, center_offset=math.inf, fill=0.0)

    short = float(min(width, height))
    offset = math.hypot(face_bbox.cx - region.cx, face_bbox.cy - region.cy) / short
    # Use the smaller face side so a wide (yawed) box is not mistaken for a
    # closer face than it is.
    fill = min(face_bbox.width, face_bbox.height) / max(1.0, region.min_diameter)

    if offset > cfg.center_tolerance:
        state = GuideState.OFF_CENTER
    elif fill < cfg.fill_min:
        state = GuideState.TOO_FAR
    elif fill > cfg.fill_max:
        state = GuideState.TOO_CLOSE
    else:
        state = GuideState.ALIGNED

    return GuideAlignment(state=state, center_offset=offset, fill=fill)
