"""Enrollment events and shared enums.

The pipeline emits; the UI subscribes. To keep that decoupling without a
callback/observer machinery that would be awkward to port to C++, the session's
`update()` returns a plain `SessionUpdate` value each frame. The UI reads it and
draws. Discrete things that happened this frame (a bucket filled, a frame
captured, completion) arrive as a list of small tagged structs in `events`.

Everything here is a flat dataclass or enum so it maps directly onto a C++
struct / enum in Phase 6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EnrollState(Enum):
    IDLE = "idle"  # waiting for a stable face
    ALIGNING = "aligning"  # face present, guiding it into the circle
    CAPTURING = "capturing"  # collecting frames across pose buckets
    PROCESSING = "processing"  # selecting frames (Phase 4: + embedding/consistency)
    DONE = "done"  # terminal: enrollment succeeded
    FAILED = "failed"  # terminal: enrollment failed

    @property
    def is_terminal(self) -> bool:
        return self in (EnrollState.DONE, EnrollState.FAILED)


class Guidance(Enum):
    """The single instruction to show the passenger right now."""

    NONE = "none"
    SHOW_FACE = "show_face"
    CENTER_FACE = "center_face"
    MOVE_CLOSER = "move_closer"
    MOVE_BACK = "move_back"
    ONE_PERSON_ONLY = "one_person_only"
    HOLD_STILL = "hold_still"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    LOOK_UP = "look_up"
    LOOK_DOWN = "look_down"
    FACE_FORWARD = "face_forward"
    COMPLETED = "completed"
    FAILED = "failed"

    @property
    def message(self) -> str:
        return _GUIDANCE_TEXT[self]


# English on purpose: the debug overlay renders with cv2 Hershey fonts, which
# have no Vietnamese diacritics. The real UI (Phase 6) will localize.
_GUIDANCE_TEXT: dict[Guidance, str] = {
    Guidance.NONE: "",
    Guidance.SHOW_FACE: "Look at the camera",
    Guidance.CENTER_FACE: "Center your face in the circle",
    Guidance.MOVE_CLOSER: "Move closer",
    Guidance.MOVE_BACK: "Move back",
    Guidance.ONE_PERSON_ONLY: "Only one person, please",
    Guidance.HOLD_STILL: "Hold still",
    Guidance.TURN_LEFT: "Slowly turn left",
    Guidance.TURN_RIGHT: "Slowly turn right",
    Guidance.LOOK_UP: "Slowly look up",
    Guidance.LOOK_DOWN: "Slowly look down",
    Guidance.FACE_FORWARD: "Face forward",
    Guidance.COMPLETED: "Enrollment complete",
    Guidance.FAILED: "Enrollment failed, please retry",
}

# Which guidance steers the passenger toward each default bucket. Keyed by
# bucket name so the direction is tied to the bucket's meaning, not to the raw
# sign of yaw/pitch (which the mirror can flip). Unknown bucket names fall back
# to FACE_FORWARD.
BUCKET_GUIDANCE: dict[str, Guidance] = {
    "FRONTAL": Guidance.FACE_FORWARD,
    "LEFT": Guidance.TURN_LEFT,
    "RIGHT": Guidance.TURN_RIGHT,
    "UP": Guidance.LOOK_UP,
    "DOWN": Guidance.LOOK_DOWN,
}


class FailReason(Enum):
    TIMEOUT = "timeout"
    TOO_FEW_FRAMES = "too_few_frames"


# ── Discrete events (one frame) ─────────────────────────────────────────


@dataclass(frozen=True)
class StateChanged:
    old: EnrollState
    new: EnrollState


@dataclass(frozen=True)
class FrameCaptured:
    bucket: str
    score: float
    total_captured: int


@dataclass(frozen=True)
class BucketFilled:
    bucket: str


@dataclass(frozen=True)
class EnrollCompleted:
    selected_count: int


@dataclass(frozen=True)
class EnrollFailed:
    reason: FailReason


# A tagged union in C++; a list of these instances here.
SessionEvent = StateChanged | FrameCaptured | BucketFilled | EnrollCompleted | EnrollFailed


@dataclass
class BucketProgress:
    """Per-bucket fill state, for the progress display."""

    name: str
    captured: int
    target: int

    @property
    def filled(self) -> bool:
        return self.captured >= self.target


@dataclass
class SessionUpdate:
    """Everything the UI needs for one frame. Returned by EnrollSession.update."""

    state: EnrollState
    guidance: Guidance
    progress: list[BucketProgress]
    events: list[SessionEvent] = field(default_factory=list)

    @property
    def total_captured(self) -> int:
        return sum(p.captured for p in self.progress)

    @property
    def total_target(self) -> int:
        return sum(p.target for p in self.progress)
