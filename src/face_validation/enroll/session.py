"""Guided enrollment state machine (PROJECT.md §6).

One `EnrollSession` runs one enrollment attempt. Feed it a `FrameResult` per
frame; it returns a `SessionUpdate` describing what to show and what happened.
It owns the guide, the collector and the selector, and it decides state — the UI
decides nothing.

State flow:

    IDLE ──stable face──► ALIGNING ──aligned + passes gates──► CAPTURING
    CAPTURING ──face lost > lost_face_seconds──► ALIGNING (captures kept)
    CAPTURING ──all buckets filled──► PROCESSING
    CAPTURING ──timeout, required buckets filled──► PROCESSING
    CAPTURING ──timeout, required buckets NOT filled──► FAILED
    PROCESSING ──frames selected──► DONE

Phase 3 stops at frame selection. PROCESSING here only runs the selector; Phase
4 will insert embedding + a consistency check into this same state, which is why
PROCESSING is its own step rather than folded into CAPTURING.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from face_validation.config import AppConfig
from face_validation.enroll.buckets import NO_BUCKET, BucketSet
from face_validation.enroll.collector import BucketCollector, CapturedFrame, CaptureOutcome
from face_validation.enroll.guide import GuideAlignment, GuideRegion, GuideState, evaluate_alignment
from face_validation.enroll.selector import select_frames
from face_validation.events import (
    BUCKET_GUIDANCE,
    BucketFilled,
    BucketProgress,
    EnrollCompleted,
    EnrollFailed,
    EnrollState,
    FailReason,
    FrameCaptured,
    Guidance,
    SessionEvent,
    SessionUpdate,
    StateChanged,
)

if TYPE_CHECKING:
    # Only a type annotation here. Importing it at runtime would form a cycle:
    # pipeline -> enroll.buckets -> enroll/__init__ -> session -> pipeline.
    from face_validation.pipeline import FrameResult


@dataclass
class EnrollResult:
    """The output of a successful enrollment: the frames to embed in Phase 4."""

    frames: list[CapturedFrame]


class EnrollSession:
    def __init__(self, cfg: AppConfig) -> None:
        if cfg.enroll is None or cfg.guide is None:
            raise ValueError("AppConfig is missing enroll or guide section")
        self._cfg = cfg
        self._session_cfg = cfg.enroll.session
        self._guide_cfg = cfg.guide
        self._buckets = BucketSet.from_config(cfg.enroll.buckets)
        self._collector = BucketCollector(self._buckets, self._session_cfg)

        self._state = EnrollState.IDLE
        self._stable_count = 0
        self._capturing_started_ts: float | None = None
        self._last_face_ts: float | None = None
        self._result: EnrollResult | None = None

    # ── public API ──────────────────────────────────────────────────────

    @property
    def state(self) -> EnrollState:
        return self._state

    @property
    def result(self) -> EnrollResult | None:
        return self._result

    @property
    def buckets(self) -> BucketSet:
        return self._buckets

    def reset(self) -> None:
        self._collector.reset()
        self._state = EnrollState.IDLE
        self._stable_count = 0
        self._capturing_started_ts = None
        self._last_face_ts = None
        self._result = None

    def guide_region(self, width: int, height: int) -> GuideRegion:
        return GuideRegion.for_frame(self._guide_cfg, width, height)

    def update(self, result: FrameResult) -> SessionUpdate:
        """Advance the machine by one frame and return what the UI should show."""
        events: list[SessionEvent] = []
        old_state = self._state
        ts = result.frame.timestamp

        alignment = self._alignment(result)
        guidance = Guidance.NONE

        if self._state == EnrollState.IDLE:
            guidance = self._step_idle(result, alignment)
        elif self._state == EnrollState.ALIGNING:
            guidance = self._step_aligning(result, alignment)
        elif self._state == EnrollState.CAPTURING:
            guidance = self._step_capturing(result, alignment, ts, events)
        elif self._state == EnrollState.PROCESSING:
            guidance = self._step_processing(events)
        elif self._state == EnrollState.DONE:
            guidance = Guidance.COMPLETED
        elif self._state == EnrollState.FAILED:
            guidance = Guidance.FAILED

        if self._state != old_state:
            events.insert(0, StateChanged(old=old_state, new=self._state))

        return SessionUpdate(
            state=self._state,
            guidance=guidance,
            progress=self._progress(),
            events=events,
        )

    # ── per-state handlers ──────────────────────────────────────────────

    def _step_idle(self, result: FrameResult, alignment: GuideAlignment) -> Guidance:
        if result.primary is None:
            self._stable_count = 0
            return Guidance.SHOW_FACE
        if len(result.faces) > 1:
            self._stable_count = 0
            return Guidance.ONE_PERSON_ONLY

        # Require a face present for a few consecutive frames so a fleeting
        # detection of someone walking past does not start an enrollment.
        self._stable_count += 1
        if self._stable_count >= self._session_cfg.idle_stable_frames:
            self._transition(EnrollState.ALIGNING)
            return self._guide_hint(alignment)
        return Guidance.SHOW_FACE

    def _step_aligning(self, result: FrameResult, alignment: GuideAlignment) -> Guidance:
        if result.primary is None:
            self._transition(EnrollState.IDLE)
            self._stable_count = 0
            return Guidance.SHOW_FACE
        if len(result.faces) > 1:
            return Guidance.ONE_PERSON_ONLY

        # Enter capturing only when the face is in the circle AND clears every
        # hard gate — this is the promotion of the Phase 2 guide into a gate.
        if alignment.aligned and result.accepted:
            self._transition(EnrollState.CAPTURING)
            self._capturing_started_ts = result.frame.timestamp
            self._last_face_ts = result.frame.timestamp
            return Guidance.HOLD_STILL
        if not alignment.aligned:
            return self._guide_hint(alignment)
        # Aligned but a gate failed (e.g. blur while settling): ask to hold.
        return Guidance.HOLD_STILL

    def _step_capturing(
        self,
        result: FrameResult,
        alignment: GuideAlignment,
        ts: float,
        events: list[SessionEvent],
    ) -> Guidance:
        # Face lost: if it stays gone too long, drop back to ALIGNING but keep
        # everything captured so far (the passenger just needs to re-center).
        if result.primary is None:
            if (
                self._last_face_ts is not None
                and (ts - self._last_face_ts) > self._session_cfg.lost_face_seconds
            ):
                self._transition(EnrollState.ALIGNING)
                return Guidance.SHOW_FACE
            return Guidance.SHOW_FACE
        if len(result.faces) > 1:
            return Guidance.ONE_PERSON_ONLY
        self._last_face_ts = ts

        # Offer every accepted, bucketed frame to the collector — even for a
        # full bucket, so a later higher-quality frame can replace a weaker one
        # (the collector's top-K logic decides). Gating on "not filled" here
        # would freeze each bucket at its first `capacity` frames, however poor.
        if result.accepted and result.bucket != NO_BUCKET:
            self._attempt_capture(result, events)

        # Completion / timeout.
        finished = self._check_completion(ts, events)
        if finished:
            return Guidance.HOLD_STILL

        return self._steer_guidance(result, alignment)

    def _step_processing(self, events: list[SessionEvent]) -> Guidance:
        frames = select_frames(self._collector.all_captured(), self._session_cfg.final_frame_count)
        # A run that reaches PROCESSING has its required buckets filled, so there
        # is always at least one frame; guard anyway.
        if not frames:
            self._transition(EnrollState.FAILED)
            events.append(EnrollFailed(FailReason.TOO_FEW_FRAMES))
            return Guidance.FAILED
        self._result = EnrollResult(frames=frames)
        self._transition(EnrollState.DONE)
        events.append(EnrollCompleted(selected_count=len(frames)))
        return Guidance.COMPLETED

    # ── helpers ─────────────────────────────────────────────────────────

    def _attempt_capture(self, result: FrameResult, events: list[SessionEvent]) -> None:
        assert result.primary is not None and result.report is not None and result.pose is not None
        bucket = result.bucket
        was_filled = self._collector.filled(bucket)

        captured = CapturedFrame(
            image=result.frame.image.copy(),
            landmarks=result.primary.landmarks.copy(),
            bbox=result.primary.bbox,
            bucket=bucket,
            score=result.report.total,
            timestamp=result.frame.timestamp,
            pose=result.pose,
        )
        outcome = self._collector.try_capture(captured)

        if outcome in (CaptureOutcome.CAPTURED, CaptureOutcome.UPGRADED):
            events.append(
                FrameCaptured(
                    bucket=bucket,
                    score=captured.score,
                    total_captured=len(self._collector.all_captured()),
                )
            )
            if not was_filled and self._collector.filled(bucket):
                events.append(BucketFilled(bucket))

    def _check_completion(self, ts: float, events: list[SessionEvent]) -> bool:
        if self._collector.all_filled():
            self._transition(EnrollState.PROCESSING)
            return True

        started = self._capturing_started_ts
        if started is not None and (ts - started) > self._session_cfg.capture_timeout_seconds:
            # Graceful timeout: succeed if the mandatory buckets are covered,
            # so an uncooperative passenger who at least gave a frontal shot is
            # not forced to start over. Otherwise fail.
            if self._collector.required_filled(self._session_cfg.required_buckets):
                self._transition(EnrollState.PROCESSING)
            else:
                self._transition(EnrollState.FAILED)
                events.append(EnrollFailed(FailReason.TIMEOUT))
            return True
        return False

    def _steer_guidance(self, result: FrameResult, alignment: GuideAlignment) -> Guidance:
        """Tell the passenger how to reach the next unfilled bucket."""
        # If they have drifted out of the circle, fix that first.
        if not alignment.aligned and alignment.state != GuideState.NO_FACE:
            return self._guide_hint(alignment)

        # Currently sitting in an unfilled bucket and being captured: hold.
        if result.bucket != NO_BUCKET and not self._collector.filled(result.bucket):
            return Guidance.HOLD_STILL

        target = self._next_target_bucket(result)
        if target is None:
            return Guidance.HOLD_STILL
        return BUCKET_GUIDANCE.get(target, Guidance.FACE_FORWARD)

    def _next_target_bucket(self, result: FrameResult) -> str | None:
        """Pick which unfilled bucket to steer toward.

        FRONTAL first when unfilled (it is the anchor pose), otherwise the
        unfilled bucket whose center is nearest the current pose, so we ask for
        the smallest movement.
        """
        unfilled = [b for b in self._buckets.buckets if not self._collector.filled(b.name)]
        if not unfilled:
            return None
        for b in unfilled:
            if b.name == "FRONTAL":
                return b.name
        if result.pose is None:
            return unfilled[0].name
        yaw, pitch = result.pose.yaw, result.pose.pitch
        nearest = min(
            unfilled,
            key=lambda b: (b.yaw_center - yaw) ** 2 + (b.pitch_center - pitch) ** 2,
        )
        return nearest.name

    def _alignment(self, result: FrameResult) -> GuideAlignment:
        bbox = result.primary.bbox if result.primary is not None else None
        return evaluate_alignment(
            bbox,
            self.guide_region(result.frame.width, result.frame.height),
            self._guide_cfg,
            result.frame.width,
            result.frame.height,
        )

    @staticmethod
    def _guide_hint(alignment: GuideAlignment) -> Guidance:
        return {
            GuideState.NO_FACE: Guidance.SHOW_FACE,
            GuideState.OFF_CENTER: Guidance.CENTER_FACE,
            GuideState.TOO_FAR: Guidance.MOVE_CLOSER,
            GuideState.TOO_CLOSE: Guidance.MOVE_BACK,
            GuideState.ALIGNED: Guidance.HOLD_STILL,
        }[alignment.state]

    def _progress(self) -> list[BucketProgress]:
        return [
            BucketProgress(
                name=b.name,
                captured=self._collector.count(b.name),
                target=self._collector.capacity(b.name),
            )
            for b in self._buckets.buckets
        ]

    def _transition(self, new: EnrollState) -> None:
        self._state = new
