"""Record raw video plus per-frame metrics for offline threshold tuning.

    python tools/record_dataset.py --label backlit-window --seconds 20

Writes into ./recordings/<timestamp>_<label>/:
    raw.mp4       source frames, unannotated
    metrics.jsonl one JSON object per frame
    meta.json     source properties and the exact config used

Why raw and not annotated: Phase 5 replays these files through a *changed*
config, and overlays baked into the pixels would be from the old thresholds.

The metrics file is what makes tuning possible without re-running the detector:
sweeping a threshold is then a pandas one-liner over metrics.jsonl.

PRIVACY: recordings contain biometric data. `.gitignore` excludes them. Get
consent before recording anyone, and delete recordings when tuning is done.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import cv2

from face_validation.capture.video_file import VideoFileSource
from face_validation.capture.webcam import WebcamSource
from face_validation.config import load_config
from face_validation.pipeline import FrameResult, ValidationPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def result_to_record(result: FrameResult) -> dict:
    rec: dict = {
        "index": result.frame.index,
        "timestamp": round(result.frame.timestamp, 6),
        "face_count": len(result.faces),
        "accepted": result.accepted,
        "score": round(result.score, 5),
        "timings_ms": {k: round(v, 3) for k, v in result.timings_ms.items()},
    }
    if result.primary is not None:
        b = result.primary.bbox
        rec["bbox"] = [round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2)]
        rec["landmarks"] = [
            [round(float(x), 2), round(float(y), 2)] for x, y in result.primary.landmarks
        ]
    if result.pose is not None:
        rec["pose"] = {
            "yaw": round(result.pose.yaw, 3),
            "pitch": round(result.pose.pitch, 3),
            "roll": round(result.pose.roll, 3),
        }
        rec["bucket"] = result.bucket
    if result.report is not None:
        rec["metrics"] = {
            k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in dataclasses.asdict(result.report.metrics).items()
        }
        rec["failed_gates"] = result.report.failed_gate_names()
        if result.report.score is not None:
            rec["components"] = {k: round(v, 5) for k, v in result.report.score.components.items()}
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Record video + metrics for tuning")
    ap.add_argument(
        "--label", required=True, help="condition being captured, e.g. 'backlit-window'"
    )
    ap.add_argument("--seconds", type=float, default=15.0, help="recording length")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--video", type=Path, default=None, help="re-process an existing file instead")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "recordings")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "-" for c in args.label)
    out_dir = args.out / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe_label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.video:
        source = VideoFileSource(args.video, loop=False, mirror=False)
    else:
        capture_cfg = cfg.capture
        if args.camera is not None:
            capture_cfg = type(capture_cfg)(**{**capture_cfg.__dict__, "webcam_index": args.camera})
        source = WebcamSource(capture_cfg)

    # force_full so that rejected frames still carry sharpness/brightness —
    # tuning needs the values of frames that *failed*, that is the whole point.
    pipeline = ValidationPipeline(cfg, force_full_metrics=True)

    writer: cv2.VideoWriter | None = None
    frames = 0
    accepted = 0
    started = time.monotonic()

    with source, (out_dir / "metrics.jsonl").open("w", encoding="utf-8") as jsonl:
        fps = source.fps if 1.0 <= source.fps <= 240.0 else 30.0
        writer = cv2.VideoWriter(
            str(out_dir / "raw.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (source.width, source.height),
        )
        if not writer.isOpened():
            print("ERROR: could not open video writer", file=sys.stderr)
            return 1

        print(f"recording to {out_dir}  (press q to stop early)")
        while True:
            frame = source.read()
            if frame is None:
                break

            writer.write(frame.image)
            result = pipeline.process(frame)
            jsonl.write(json.dumps(result_to_record(result)) + "\n")

            frames += 1
            accepted += int(result.accepted)

            if not args.no_preview:
                from face_validation.ui import overlay

                cv2.imshow("recording", overlay.render(result, 0.0))
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if args.video is None and (time.monotonic() - started) >= args.seconds:
                break

    if writer is not None:
        writer.release()
    if not args.no_preview:
        cv2.destroyAllWindows()

    meta = {
        "label": args.label,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frames": frames,
        "accepted": accepted,
        "source": {"width": source.width, "height": source.height, "fps": source.fps},
        "config": str(args.config) if args.config else "config/default.yaml",
        "detector_model": cfg.detector.model_path if cfg.detector else None,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rate = 100.0 * accepted / frames if frames else 0.0
    print(f"\n{frames} frames, {accepted} accepted ({rate:.1f}%)")
    print(f"written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
