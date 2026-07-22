"""Head-pose estimation from the 5 SCRFD landmarks.

We recover (yaw, pitch, roll) by fitting a fixed 3D face model to the 2D
landmarks with cv2.solvePnP, then decomposing the rotation into Euler angles.

Two honesty notes carried over from PROJECT.md:

* With only 5 points and no camera calibration, these angles are good enough to
  sort a face into a coarse pose bucket. They are NOT a precise measurement, and
  nothing downstream should treat a 3-degree difference as meaningful.
* The sign of each axis depends on the camera convention, the Y-up/Y-down flip
  and — here — the mirrored preview. Rather than hard-code a guess, the signs
  live in config (`pose.axis_signs`) and are pinned by a deterministic
  round-trip test. If the demo shows yaw or pitch inverted, flip it in config,
  not in code.

Phase 2 scope: this module produces angles and the bucket layer sorts them. It
does NOT feed pose into the quality score yet — a pose score needs a *target*
pose, which is the enrollment session's job in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from face_validation.config import PoseConfig
from face_validation.types import Face


@dataclass(frozen=True)
class PoseAngles:
    """Head orientation in degrees. All three are 0 for a face looking straight
    at the camera, held level.

    Documented convention (after `axis_signs` is applied):
      yaw   > 0  turning toward the viewer's right
      pitch > 0  chin up / looking up
      roll  > 0  head tilted so the viewer's-right eye drops
    """

    yaw: float
    pitch: float
    roll: float

    def as_tuple(self) -> tuple[float, float, float]:
        return self.yaw, self.pitch, self.roll


def _normalize_angle(deg: float) -> float:
    """Fold an Euler angle into (-90, 90].

    decomposeProjectionMatrix reports the same orientation as either `a` or
    `a ± 180`; for head poses that never exceed ~45 degrees, the representative
    in (-90, 90] is always the physically correct one.
    """
    while deg > 90.0:
        deg -= 180.0
    while deg <= -90.0:
        deg += 180.0
    return deg


class PoseEstimator:
    """Stateless per-frame pose from landmarks. Reusable across frames."""

    def __init__(self, cfg: PoseConfig) -> None:
        # (5, 3) canonical model, ordered to match LMK_* in types.py.
        self._model = cfg.model_points.astype(np.float64)
        self._sign = np.array(
            [cfg.axis_signs["yaw"], cfg.axis_signs["pitch"], cfg.axis_signs["roll"]],
            dtype=np.float64,
        )
        self._dist = np.zeros((4, 1), dtype=np.float64)

    def _camera_matrix(self, width: int, height: int) -> np.ndarray:
        # No calibration: approximate the focal length by the image width and
        # put the principal point at the image center. This is the standard
        # uncalibrated head-pose approximation; it biases absolute angles a
        # little but keeps them monotonic, which is all bucketing needs.
        focal = float(width)
        return np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def estimate(self, face: Face, width: int, height: int) -> PoseAngles | None:
        image_points = face.landmarks.astype(np.float64)
        camera_matrix = self._camera_matrix(width, height)

        ok, rvec, _tvec = cv2.solvePnP(
            self._model,
            image_points,
            camera_matrix,
            self._dist,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok:
            return None

        rotation, _ = cv2.Rodrigues(rvec)
        # decomposeProjectionMatrix wants a 3x4 [R|t]; t is irrelevant to the
        # Euler angles, so a zero translation is fine.
        proj = np.hstack((rotation, np.zeros((3, 1), dtype=np.float64)))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)

        pitch = _normalize_angle(float(euler[0][0]))
        yaw = _normalize_angle(float(euler[1][0]))
        roll = _normalize_angle(float(euler[2][0]))

        signed = self._sign * np.array([yaw, pitch, roll], dtype=np.float64)
        return PoseAngles(yaw=float(signed[0]), pitch=float(signed[1]), roll=float(signed[2]))


class PoseSmoother:
    """Temporal smoothing of raw pose.

    Pose from 5 points is jittery frame-to-frame; a bucket boundary crossed by
    noise would make the guidance flicker. Two strategies, chosen in config:

    * `median` over a short window rejects single-frame outliers outright. It is
      the default because one bad solvePnP frame should not move the bucket.
    * `ema` is cheaper (one float of state per axis) and smoother on continuous
      motion, but lets a lone outlier leak through.

    Both are trivially portable to C++ (EMA is one multiply-add; median needs a
    small fixed ring buffer).
    """

    def __init__(self, cfg: PoseConfig) -> None:
        self._method = cfg.smoothing_method
        self._window = cfg.smoothing_window
        self._alpha = cfg.smoothing_ema_alpha
        self._reset_gap = cfg.smoothing_reset_gap_seconds

        self._history: list[tuple[float, float, float]] = []
        self._ema: tuple[float, float, float] | None = None
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        self._history.clear()
        self._ema = None
        self._last_timestamp = None

    def update(self, pose: PoseAngles, timestamp: float) -> PoseAngles:
        # A gap longer than the reset threshold means the track was lost; the
        # old samples describe a different acquisition and must be dropped.
        if (
            self._last_timestamp is not None
            and (timestamp - self._last_timestamp) > self._reset_gap
        ):
            self.reset()
        self._last_timestamp = timestamp

        raw = pose.as_tuple()
        if self._method == "median":
            self._history.append(raw)
            if len(self._history) > self._window:
                self._history.pop(0)
            arr = np.asarray(self._history, dtype=np.float64)
            med = np.median(arr, axis=0)
            return PoseAngles(yaw=float(med[0]), pitch=float(med[1]), roll=float(med[2]))

        # ema
        if self._ema is None:
            self._ema = raw
        else:
            a = self._alpha
            self._ema = tuple(a * r + (1.0 - a) * e for r, e in zip(raw, self._ema, strict=True))
        return PoseAngles(yaw=self._ema[0], pitch=self._ema[1], roll=self._ema[2])
