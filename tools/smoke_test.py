"""Smoke test: load the detector, run it, report shapes and timing.

Answers "is the toolchain wired up correctly" without needing a camera or a
face. It does NOT verify detection accuracy — for that, run the demo and look
at your own face.

    python tools/smoke_test.py
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from face_validation.config import load_config
from face_validation.pipeline import ValidationPipeline
from face_validation.types import Frame


def main() -> int:
    cfg = load_config()
    model_path = cfg.resolve_path(cfg.detector.model_path)
    print(f"model:  {model_path}")
    if not model_path.is_file():
        print("MISSING — run: python tools/download_models.py", file=sys.stderr)
        return 1
    print(f"size:   {model_path.stat().st_size / 1e6:.1f} MB")

    t0 = time.perf_counter()
    pipeline = ValidationPipeline(cfg, force_full_metrics=True)
    print(f"load:   {(time.perf_counter() - t0) * 1000:.0f} ms")
    print(f"input:  {pipeline.detector_input_size}")

    # A textured noise image: exercises the full decode path including NMS on
    # whatever spurious low-confidence proposals appear, which a flat black
    # image would not.
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    noise = cv2.GaussianBlur(noise, (5, 5), 2)

    latencies: list[float] = []
    for i in range(12):
        frame = Frame(image=noise, index=i, timestamp=i / 30.0)
        t = time.perf_counter()
        result = pipeline.process(frame)
        latencies.append((time.perf_counter() - t) * 1000.0)

    warm = latencies[2:]  # drop the first runs: allocator and thread-pool warmup
    print(f"faces:  {len(result.faces)} (0 expected on noise)")
    print(
        f"latency: mean {sum(warm) / len(warm):.1f} ms | "
        f"min {min(warm):.1f} | max {max(warm):.1f} "
        f"-> {1000.0 / (sum(warm) / len(warm)):.1f} FPS ceiling"
    )

    # Also confirm the source abstraction can enumerate a camera without the
    # demo's window, so a failure here points at the camera, not at OpenCV GUI.
    print("\nprobing webcam...")
    cap = cv2.VideoCapture(cfg.capture.webcam_index, cv2.CAP_DSHOW)
    if cap.isOpened():
        ok, img = cap.read()
        print(f"webcam {cfg.capture.webcam_index}: OK, frame {img.shape if ok else 'read failed'}")
    else:
        print(f"webcam {cfg.capture.webcam_index}: not available (demo will need --video)")
    cap.release()

    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
