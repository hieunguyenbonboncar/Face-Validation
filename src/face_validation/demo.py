"""Live demo: `python -m face_validation.demo`

Debug harness for detection, quality metrics, pose and buckets. With `--enroll`
it runs the full guided enrollment session (Phase 3): guidance banner, per-bucket
progress, and frame selection on completion.

Keys:
  q / ESC   quit
  space     pause
  s         save the current annotated frame to ./recordings/
  r         restart the enrollment session (with --enroll)
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2

from face_validation.capture.base import FrameSource
from face_validation.capture.video_file import VideoFileSource
from face_validation.capture.webcam import WebcamSource
from face_validation.config import load_config
from face_validation.enroll.guide import GuideRegion, evaluate_alignment
from face_validation.enroll.session import EnrollSession
from face_validation.events import EnrollState
from face_validation.pipeline import ValidationPipeline
from face_validation.ui import overlay

WINDOW = "Face Validation"


class FpsMeter:
    """Rolling FPS over a short window; an all-time average hides stalls."""

    def __init__(self, window: int = 30) -> None:
        self._times: collections.deque[float] = collections.deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.perf_counter())
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


def build_source(args: argparse.Namespace, cfg) -> FrameSource:
    if args.video:
        return VideoFileSource(args.video, loop=args.loop, mirror=False)
    capture_cfg = cfg.capture
    if args.camera is not None:
        capture_cfg = type(capture_cfg)(**{**capture_cfg.__dict__, "webcam_index": args.camera})
    return WebcamSource(capture_cfg)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Face Validation live demo")
    p.add_argument("--config", type=Path, default=None, help="path to YAML config")
    p.add_argument("--camera", type=int, default=None, help="webcam index (overrides config)")
    p.add_argument("--video", type=Path, default=None, help="read from a video file instead")
    p.add_argument("--loop", action="store_true", help="loop the video file")
    p.add_argument(
        "--headless",
        action="store_true",
        help="no window; print stats to stdout (for benchmarking)",
    )
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = unlimited)")
    p.add_argument(
        "--enroll",
        action="store_true",
        help="run the guided enrollment session (Phase 3)",
    )
    p.add_argument(
        "--save-enrolled",
        action="store_true",
        help="with --enroll, write the selected frames to ./recordings/ on completion",
    )
    return p.parse_args(argv)


def _report_session_events(update) -> None:
    """Echo discrete enrollment events to stdout so a headless run is legible."""
    from face_validation.events import (
        BucketFilled,
        EnrollCompleted,
        EnrollFailed,
        FrameCaptured,
        StateChanged,
    )

    for ev in update.events:
        if isinstance(ev, StateChanged):
            print(f"[state] {ev.old.value} -> {ev.new.value}")
        elif isinstance(ev, FrameCaptured):
            print(f"[capture] {ev.bucket} score={ev.score:.3f} total={ev.total_captured}")
        elif isinstance(ev, BucketFilled):
            print(f"[bucket filled] {ev.bucket}")
        elif isinstance(ev, EnrollCompleted):
            print(f"[completed] selected {ev.selected_count} frames")
        elif isinstance(ev, EnrollFailed):
            print(f"[failed] {ev.reason.value}")


def _save_enrolled(session, save_dir: Path) -> None:
    result = session.result
    if result is None:
        return
    out_dir = save_dir / f"enroll_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(result.frames):
        name = f"{i:02d}_{frame.bucket}_score{frame.score:.3f}.png"
        cv2.imwrite(str(out_dir / name), frame.image)
    print(f"saved {len(result.frames)} enrolled frames to {out_dir}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    # force_full_metrics: the demo must show every metric even on rejected
    # frames, otherwise you cannot see *why* something was rejected. The
    # enrollment pipeline leaves this off and skips the pixel work.
    pipeline = ValidationPipeline(cfg, force_full_metrics=True)
    source = build_source(args, cfg)
    bucket_names = pipeline.buckets.names
    session = EnrollSession(cfg) if args.enroll else None

    print(f"detector input size: {pipeline.detector_input_size}")
    if session is not None:
        print("enrollment mode: guide your face into the circle and follow the prompts")
    print(f"buckets: {bucket_names}")

    fps_meter = FpsMeter()
    paused = False
    guide = None
    frames = 0
    accepted = 0
    save_dir = Path("recordings")

    with source:
        print(f"source: {source.width}x{source.height} @ {source.fps:.1f} fps")
        while True:
            if not paused:
                frame = source.read()
                if frame is None:
                    print("source exhausted")
                    break

                result = pipeline.process(frame)
                fps = fps_meter.tick()
                frames += 1
                if result.accepted:
                    accepted += 1

                guide = None
                if cfg.guide is not None and cfg.guide.enabled:
                    region = GuideRegion.for_frame(cfg.guide, frame.width, frame.height)
                    bbox = result.primary.bbox if result.primary is not None else None
                    alignment = evaluate_alignment(
                        bbox, region, cfg.guide, frame.width, frame.height
                    )
                    guide = (region, alignment)

                session_update = None
                if session is not None:
                    session_update = session.update(result)
                    _report_session_events(session_update)
                    if session.state == EnrollState.DONE and args.save_enrolled:
                        _save_enrolled(session, save_dir)
                        args.save_enrolled = False  # write once per completion

                if args.headless:
                    if frames % 30 == 0:
                        print(
                            f"frame {frames:5d} fps={fps:5.1f} "
                            f"score={result.score:.3f} accepted={accepted}/{frames}"
                        )
                else:
                    cv2.imshow(
                        WINDOW, overlay.render(result, fps, bucket_names, guide, session_update)
                    )

                if args.max_frames and frames >= args.max_frames:
                    break

            if not args.headless:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                if key == ord("s") and not paused:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    out = save_dir / f"frame_{int(time.time())}_{frames:05d}.png"
                    cv2.imwrite(str(out), overlay.render(result, fps, bucket_names, guide))
                    print(f"saved {out}")
                if key == ord("r") and session is not None:
                    session.reset()
                    print("session reset")

    if not args.headless:
        cv2.destroyAllWindows()

    if frames:
        print(f"\n{frames} frames, {accepted} accepted ({100.0 * accepted / frames:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
