"""Live face recognition from the webcam.

    python tools/recognize_live.py                 # webcam, default config
    python tools/recognize_live.py --video clip.mp4 --loop
    python tools/recognize_live.py --headless --max-frames 300

Identifies every face in view against the enrolled templates in the store and
draws each with its name once the identity is confirmed over a few frames. Enroll
people first (video API or tools/verify_enrollment.py builds templates; this tool
reads whatever is in the configured store).

Keys: q / ESC quit, space pause.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2

from face_validation.capture.video_file import VideoFileSource
from face_validation.capture.webcam import WebcamSource
from face_validation.config import load_config
from face_validation.recognize.engine import build_recognition_engine
from face_validation.ui import overlay

WINDOW = "Face Recognition"


class FpsMeter:
    def __init__(self, window: int = 30) -> None:
        self._times: collections.deque[float] = collections.deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.perf_counter())
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Live face recognition")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--camera", type=int, default=None, help="webcam index (overrides config)")
    p.add_argument("--video", type=Path, default=None, help="read from a video file instead")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def build_source(args, cfg):
    if args.video:
        return VideoFileSource(args.video, loop=args.loop, mirror=cfg.capture.mirror)
    capture_cfg = cfg.capture
    if args.camera is not None:
        capture_cfg = type(capture_cfg)(**{**capture_cfg.__dict__, "webcam_index": args.camera})
    return WebcamSource(capture_cfg)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    engine = build_recognition_engine(cfg)
    print(f"enrolled templates: {engine.recognizer.template_count}")
    if engine.recognizer.template_count == 0:
        print("WARNING: no enrolled templates in the store; every face reads as unknown")

    source = build_source(args, cfg)
    fps_meter = FpsMeter()
    paused = False
    frames = 0

    with source:
        print(f"source: {source.width}x{source.height} @ {source.fps:.1f} fps")
        while True:
            if not paused:
                frame = source.read()
                if frame is None:
                    print("source exhausted")
                    break
                tracked = engine.process(frame.image)
                fps = fps_meter.tick()
                frames += 1

                if args.headless:
                    if frames % 30 == 0:
                        named = [t.subject_id for t in tracked if t.subject_id]
                        print(
                            f"frame {frames:5d} fps={fps:5.1f} faces={len(tracked)} named={named}"
                        )
                else:
                    canvas = overlay.render_recognition(
                        frame.image, tracked, fps, engine.recognizer.template_count
                    )
                    cv2.imshow(WINDOW, canvas)

                if args.max_frames and frames >= args.max_frames:
                    break

            if not args.headless:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused

    if not args.headless:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
