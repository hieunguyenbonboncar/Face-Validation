"""Typed configuration loaded from YAML.

Every tunable number in the system lives in the YAML file, never in code.

Loading is **strict**: unknown keys, missing keys, wrong types and impossible
ranges all raise at startup. That strictness is the whole point. A silently
ignored `score_threhsold` would leave the detector running at a default
threshold while the operator believes they tightened it — the kind of bug that
surfaces months later as "recognition got worse and nobody knows when".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# The project root is derived from this file's location, never from where the
# config file happens to sit. A config passed with --config from an arbitrary
# directory must still resolve `models/...` against the project, not against
# whatever directory the operator was standing in.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

# Score components the scorer knows how to produce. A weight for anything else
# is a typo, and silently dropping it would quietly change how frames rank.
KNOWN_WEIGHTS = frozenset(
    {"sharpness", "pose", "face_size", "illumination", "centering", "det_score"}
)


class ConfigError(ValueError):
    """Raised for any malformed configuration. Always names the offending key."""


# ──────────────────────────── strict readers ────────────────────────────


def _check_keys(d: Any, allowed: set[str], required: set[str], where: str) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(d).__name__}")
    unknown = set(d) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")
    missing = required - set(d)
    if missing:
        raise ConfigError(f"{where}: missing required key(s) {sorted(missing)}")
    return d


def _num(d: dict[str, Any], key: str, where: str, *, default: float | None = None) -> float:
    if key not in d:
        if default is None:
            raise ConfigError(f"{where}.{key}: required")
        return default
    v = d[key]
    # bool is a subclass of int in Python; `mirror: true` where a number is
    # expected must not silently become 1.0.
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{where}.{key}: expected a number, got {v!r}")
    if not math.isfinite(float(v)):
        raise ConfigError(f"{where}.{key}: must be finite, got {v!r}")
    return float(v)


def _integer(d: dict[str, Any], key: str, where: str, *, default: int | None = None) -> int:
    if key not in d:
        if default is None:
            raise ConfigError(f"{where}.{key}: required")
        return default
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{where}.{key}: expected an integer, got {v!r}")
    return int(v)


def _boolean(d: dict[str, Any], key: str, where: str, *, default: bool | None = None) -> bool:
    if key not in d:
        if default is None:
            raise ConfigError(f"{where}.{key}: required")
        return default
    v = d[key]
    # Quoted YAML like `mirror: "false"` is truthy under bool() — reject it
    # rather than turning the mirror on when the operator asked for it off.
    if not isinstance(v, bool):
        raise ConfigError(f"{where}.{key}: expected true/false, got {v!r}")
    return v


def _text(d: dict[str, Any], key: str, where: str, *, default: str | None = None) -> str:
    if key not in d:
        if default is None:
            raise ConfigError(f"{where}.{key}: required")
        return default
    v = d[key]
    if not isinstance(v, str):
        raise ConfigError(f"{where}.{key}: expected a string, got {v!r}")
    return v


def _text_list(d: dict[str, Any], key: str, where: str, *, default: list[str] | None = None):
    if key not in d:
        if default is None:
            raise ConfigError(f"{where}.{key}: required")
        return list(default)
    v = d[key]
    # A bare `providers: CPUExecutionProvider` would become a list of single
    # characters under list(), and onnxruntime would reject it far from here.
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ConfigError(f"{where}.{key}: expected a list of strings, got {v!r}")
    if not v:
        raise ConfigError(f"{where}.{key}: must not be empty")
    return list(v)


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


# ──────────────────────────── normalizers ────────────────────────────


@dataclass(frozen=True)
class Ramp:
    """Piecewise-linear ramp: score 0 at or below `poor`, 1 at or above `good`."""

    poor: float
    good: float

    def apply(self, value: float) -> float:
        if self.good == self.poor:
            return 1.0 if value >= self.good else 0.0
        return _clamp01((value - self.poor) / (self.good - self.poor))

    @staticmethod
    def from_dict(d: Any, where: str) -> Ramp:
        _check_keys(d, {"poor", "good"}, {"poor", "good"}, where)
        poor, good = _num(d, "poor", where), _num(d, "good", where)
        # An inverted ramp would make better measurements score lower — a sign
        # error that produces a plausible-looking score and ruins enrollment.
        if poor > good:
            raise ConfigError(f"{where}: poor ({poor}) must be <= good ({good})")
        return Ramp(poor=poor, good=good)


@dataclass(frozen=True)
class Trapezoid:
    """Plateau of 1.0 between `low` and `high`, falling to 0 at the hard bounds."""

    hard_low: float
    low: float
    high: float
    hard_high: float

    def apply(self, value: float) -> float:
        if value <= self.hard_low or value >= self.hard_high:
            return 0.0
        if value < self.low:
            return _clamp01((value - self.hard_low) / max(1e-6, self.low - self.hard_low))
        if value > self.high:
            return _clamp01((self.hard_high - value) / max(1e-6, self.hard_high - self.high))
        return 1.0

    @staticmethod
    def from_dict(d: Any, where: str) -> Trapezoid:
        keys = {"hard_low", "low", "high", "hard_high"}
        _check_keys(d, keys, keys, where)
        hl = _num(d, "hard_low", where)
        lo = _num(d, "low", where)
        hi = _num(d, "high", where)
        hh = _num(d, "hard_high", where)
        if not (hl <= lo <= hi <= hh):
            raise ConfigError(
                f"{where}: require hard_low <= low <= high <= hard_high, "
                f"got {hl} <= {lo} <= {hi} <= {hh}"
            )
        return Trapezoid(hard_low=hl, low=lo, high=hi, hard_high=hh)


# ──────────────────────────── sections ────────────────────────────


@dataclass(frozen=True)
class CaptureConfig:
    webcam_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str = "MJPG"
    mirror: bool = True

    @staticmethod
    def from_dict(d: Any) -> CaptureConfig:
        where = "capture"
        allowed = {"webcam_index", "width", "height", "fps", "fourcc", "mirror"}
        _check_keys(d, allowed, set(), where)
        cfg = CaptureConfig(
            webcam_index=_integer(d, "webcam_index", where, default=0),
            width=_integer(d, "width", where, default=1280),
            height=_integer(d, "height", where, default=720),
            fps=_integer(d, "fps", where, default=30),
            fourcc=_text(d, "fourcc", where, default="MJPG"),
            mirror=_boolean(d, "mirror", where, default=True),
        )
        if cfg.webcam_index < 0:
            raise ConfigError(f"{where}.webcam_index: must be >= 0")
        if cfg.width <= 0 or cfg.height <= 0:
            raise ConfigError(f"{where}: width and height must be positive")
        if cfg.fps <= 0:
            raise ConfigError(f"{where}.fps: must be positive")
        if cfg.fourcc and len(cfg.fourcc) != 4:
            raise ConfigError(f"{where}.fourcc: must be exactly 4 characters, got {cfg.fourcc!r}")
        return cfg


@dataclass(frozen=True)
class DetectorConfig:
    model_path: str
    det_size: tuple[int, int]
    score_threshold: float
    nms_threshold: float
    providers: list[str]
    intra_op_threads: int

    @staticmethod
    def from_dict(d: Any) -> DetectorConfig:
        where = "detector"
        allowed = {
            "model_path",
            "det_size",
            "score_threshold",
            "nms_threshold",
            "providers",
            "intra_op_threads",
        }
        _check_keys(d, allowed, {"model_path", "det_size"}, where)

        size = d["det_size"]
        if (
            not isinstance(size, list)
            or len(size) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in size)
        ):
            raise ConfigError(
                f"{where}.det_size: expected [width, height] as integers, got {size!r}"
            )
        if size[0] <= 0 or size[1] <= 0:
            raise ConfigError(f"{where}.det_size: must be positive")
        # SCRFD lays anchors on feature maps of size input/stride. A dimension
        # that is not a multiple of every stride yields a feature map whose
        # length disagrees with the anchor grid, silently pairing predictions
        # with the wrong anchor centers. 32 covers the 3-level SCRFD variants;
        # the detector re-checks against the model's actual strides at load.
        for name, value in (("width", size[0]), ("height", size[1])):
            if value % 32 != 0:
                raise ConfigError(
                    f"{where}.det_size: {name} ({value}) must be a multiple of 32 so that "
                    f"every FPN stride divides it evenly"
                )

        score = _num(d, "score_threshold", where, default=0.5)
        nms = _num(d, "nms_threshold", where, default=0.4)
        if not 0.0 <= score <= 1.0:
            raise ConfigError(f"{where}.score_threshold: must be in [0, 1], got {score}")
        if not 0.0 < nms <= 1.0:
            raise ConfigError(f"{where}.nms_threshold: must be in (0, 1], got {nms}")

        threads = _integer(d, "intra_op_threads", where, default=0)
        if threads < 0:
            raise ConfigError(f"{where}.intra_op_threads: must be >= 0")

        return DetectorConfig(
            model_path=_text(d, "model_path", where),
            det_size=(int(size[0]), int(size[1])),
            score_threshold=score,
            nms_threshold=nms,
            providers=_text_list(d, "providers", where, default=["CPUExecutionProvider"]),
            intra_op_threads=threads,
        )


@dataclass(frozen=True)
class GateConfig:
    min_det_score: float
    max_faces: int
    min_face_size_ratio: float
    min_edge_margin_ratio: float
    max_roll_deg: float
    min_sharpness: float
    brightness_min: float
    brightness_max: float
    max_motion: float

    @staticmethod
    def from_dict(d: Any) -> GateConfig:
        where = "quality.gates"
        keys = {
            "min_det_score",
            "max_faces",
            "min_face_size_ratio",
            "min_edge_margin_ratio",
            "max_roll_deg",
            "min_sharpness",
            "brightness_min",
            "brightness_max",
            "max_motion",
        }
        _check_keys(d, keys, keys, where)
        cfg = GateConfig(
            min_det_score=_num(d, "min_det_score", where),
            max_faces=_integer(d, "max_faces", where),
            min_face_size_ratio=_num(d, "min_face_size_ratio", where),
            min_edge_margin_ratio=_num(d, "min_edge_margin_ratio", where),
            max_roll_deg=_num(d, "max_roll_deg", where),
            min_sharpness=_num(d, "min_sharpness", where),
            brightness_min=_num(d, "brightness_min", where),
            brightness_max=_num(d, "brightness_max", where),
            max_motion=_num(d, "max_motion", where),
        )
        if cfg.brightness_min > cfg.brightness_max:
            raise ConfigError(
                f"{where}: brightness_min ({cfg.brightness_min}) must be "
                f"<= brightness_max ({cfg.brightness_max})"
            )
        if cfg.max_faces < 1:
            raise ConfigError(f"{where}.max_faces: must be >= 1")
        if not 0.0 <= cfg.min_det_score <= 1.0:
            raise ConfigError(f"{where}.min_det_score: must be in [0, 1]")
        if cfg.min_face_size_ratio < 0.0:
            raise ConfigError(f"{where}.min_face_size_ratio: must be >= 0")
        if cfg.max_roll_deg < 0.0:
            raise ConfigError(f"{where}.max_roll_deg: must be >= 0 (it is compared to |roll|)")
        if cfg.max_motion < 0.0:
            raise ConfigError(f"{where}.max_motion: must be >= 0")
        return cfg


@dataclass(frozen=True)
class NormalizeConfig:
    sharpness: Ramp
    face_size: Ramp
    contrast: Ramp
    det_score: Ramp
    brightness: Trapezoid
    centering_max_offset: float

    @staticmethod
    def from_dict(d: Any) -> NormalizeConfig:
        where = "quality.normalize"
        keys = {"sharpness", "face_size", "contrast", "det_score", "brightness", "centering"}
        _check_keys(d, keys, keys, where)

        centering = d["centering"]
        _check_keys(centering, {"max_offset"}, {"max_offset"}, f"{where}.centering")
        max_offset = _num(centering, "max_offset", f"{where}.centering")
        # The scorer divides by this. A zero or negative value would send every
        # face that is not perfectly centered straight to a zero component.
        if max_offset <= 0.0:
            raise ConfigError(f"{where}.centering.max_offset: must be > 0, got {max_offset}")

        return NormalizeConfig(
            sharpness=Ramp.from_dict(d["sharpness"], f"{where}.sharpness"),
            face_size=Ramp.from_dict(d["face_size"], f"{where}.face_size"),
            contrast=Ramp.from_dict(d["contrast"], f"{where}.contrast"),
            det_score=Ramp.from_dict(d["det_score"], f"{where}.det_score"),
            brightness=Trapezoid.from_dict(d["brightness"], f"{where}.brightness"),
            centering_max_offset=max_offset,
        )


@dataclass(frozen=True)
class QualityConfig:
    gates: GateConfig
    normalize: NormalizeConfig
    weights: dict[str, float]
    illumination_mix: dict[str, float]

    @staticmethod
    def from_dict(d: Any) -> QualityConfig:
        where = "quality"
        _check_keys(
            d,
            {"gates", "normalize", "weights", "illumination_mix"},
            {"gates", "normalize", "weights", "illumination_mix"},
            where,
        )

        raw_weights = d["weights"]
        # Weights are validated against KNOWN_WEIGHTS rather than merely read,
        # because the scorer takes the intersection of components and weights:
        # a misspelled `sharpnes` would drop sharpness from the score entirely
        # and still produce a confident-looking number.
        _check_keys(raw_weights, set(KNOWN_WEIGHTS), set(), f"{where}.weights")
        weights: dict[str, float] = {}
        for key in raw_weights:
            value = _num(raw_weights, key, f"{where}.weights")
            if value < 0.0:
                raise ConfigError(f"{where}.weights.{key}: must be >= 0, got {value}")
            weights[key] = value
        if sum(weights.values()) <= 0.0:
            raise ConfigError(f"{where}.weights: at least one weight must be > 0")

        mix_keys = {"brightness", "contrast"}
        raw_mix = d["illumination_mix"]
        _check_keys(raw_mix, mix_keys, mix_keys, f"{where}.illumination_mix")
        mix: dict[str, float] = {}
        for key in mix_keys:
            value = _num(raw_mix, key, f"{where}.illumination_mix")
            if value < 0.0:
                raise ConfigError(f"{where}.illumination_mix.{key}: must be >= 0, got {value}")
            mix[key] = value
        mix_total = sum(mix.values())
        if abs(mix_total - 1.0) > 1e-6:
            raise ConfigError(f"{where}.illumination_mix: must sum to 1.0, got {mix_total}")

        return QualityConfig(
            gates=GateConfig.from_dict(d["gates"]),
            normalize=NormalizeConfig.from_dict(d["normalize"]),
            weights=weights,
            illumination_mix=mix,
        )


@dataclass(frozen=True)
class PoseConfig:
    model_points: np.ndarray  # (5, 3) float64, ordered to match LMK_*
    axis_signs: dict[str, float]  # {"yaw": ±1, "pitch": ±1, "roll": ±1}
    smoothing_method: str  # "median" | "ema"
    smoothing_window: int
    smoothing_ema_alpha: float
    smoothing_reset_gap_seconds: float

    @staticmethod
    def from_dict(d: Any) -> PoseConfig:
        where = "pose"
        _check_keys(
            d,
            {"model_points_mm", "axis_signs", "smoothing"},
            {"model_points_mm", "axis_signs", "smoothing"},
            where,
        )

        raw_points = d["model_points_mm"]
        if not isinstance(raw_points, list) or len(raw_points) != 5:
            raise ConfigError(f"{where}.model_points_mm: expected 5 [x, y, z] points")
        points: list[list[float]] = []
        for i, pt in enumerate(raw_points):
            if not isinstance(pt, list) or len(pt) != 3:
                raise ConfigError(f"{where}.model_points_mm[{i}]: expected [x, y, z]")
            points.append([_as_number(v, f"{where}.model_points_mm[{i}]") for v in pt])
        model = np.asarray(points, dtype=np.float64)

        raw_signs = d["axis_signs"]
        sign_keys = {"yaw", "pitch", "roll"}
        _check_keys(raw_signs, sign_keys, sign_keys, f"{where}.axis_signs")
        signs: dict[str, float] = {}
        for key in sign_keys:
            v = _num(raw_signs, key, f"{where}.axis_signs")
            if v not in (1.0, -1.0):
                raise ConfigError(f"{where}.axis_signs.{key}: must be +1 or -1, got {v}")
            signs[key] = v

        sm = d["smoothing"]
        sm_keys = {"method", "window", "ema_alpha", "reset_gap_seconds"}
        _check_keys(sm, sm_keys, sm_keys, f"{where}.smoothing")
        method = _text(sm, "method", f"{where}.smoothing")
        if method not in ("median", "ema"):
            raise ConfigError(
                f"{where}.smoothing.method: must be 'median' or 'ema', got {method!r}"
            )
        window = _integer(sm, "window", f"{where}.smoothing")
        if window < 1:
            raise ConfigError(f"{where}.smoothing.window: must be >= 1")
        alpha = _num(sm, "ema_alpha", f"{where}.smoothing")
        if not 0.0 < alpha <= 1.0:
            raise ConfigError(f"{where}.smoothing.ema_alpha: must be in (0, 1], got {alpha}")
        gap = _num(sm, "reset_gap_seconds", f"{where}.smoothing")
        if gap <= 0.0:
            raise ConfigError(f"{where}.smoothing.reset_gap_seconds: must be > 0")

        return PoseConfig(
            model_points=model,
            axis_signs=signs,
            smoothing_method=method,
            smoothing_window=window,
            smoothing_ema_alpha=alpha,
            smoothing_reset_gap_seconds=gap,
        )


@dataclass(frozen=True)
class BucketConfig:
    name: str
    yaw_min: float
    yaw_max: float
    pitch_min: float
    pitch_max: float
    capacity: int

    @staticmethod
    def from_dict(d: Any, index: int) -> BucketConfig:
        where = f"enroll.buckets[{index}]"
        keys = {"name", "yaw", "pitch", "capacity"}
        _check_keys(d, keys, keys, where)
        name = _text(d, "name", where)
        yaw = _range_pair(d["yaw"], f"{where}.yaw")
        pitch = _range_pair(d["pitch"], f"{where}.pitch")
        capacity = _integer(d, "capacity", where)
        if capacity < 1:
            raise ConfigError(f"{where}.capacity: must be >= 1")
        return BucketConfig(
            name=name,
            yaw_min=yaw[0],
            yaw_max=yaw[1],
            pitch_min=pitch[0],
            pitch_max=pitch[1],
            capacity=capacity,
        )


@dataclass(frozen=True)
class SessionConfig:
    idle_stable_frames: int  # consecutive stable-face frames to leave IDLE
    lost_face_seconds: float  # face gone this long in CAPTURING -> back to ALIGNING
    capture_timeout_seconds: float  # too long in CAPTURING -> finish or fail
    min_capture_interval_seconds: float  # dedup: min gap between captures in a bucket
    landmark_dedup_distance: float  # dedup: min landmark move (fraction of iod) to be novel
    final_frame_count: int  # N frames the selector should return
    required_buckets: list[str]  # must be filled for a successful enrollment

    @staticmethod
    def from_dict(d: Any, bucket_names: set[str]) -> SessionConfig:
        where = "enroll.session"
        keys = {
            "idle_stable_frames",
            "lost_face_seconds",
            "capture_timeout_seconds",
            "min_capture_interval_seconds",
            "landmark_dedup_distance",
            "final_frame_count",
            "required_buckets",
        }
        _check_keys(d, keys, keys, where)

        required = d["required_buckets"]
        if not isinstance(required, list) or not all(isinstance(x, str) for x in required):
            raise ConfigError(f"{where}.required_buckets: expected a list of strings")
        unknown = set(required) - bucket_names
        if unknown:
            raise ConfigError(
                f"{where}.required_buckets: {sorted(unknown)} are not bucket names "
                f"{sorted(bucket_names)}"
            )

        cfg = SessionConfig(
            idle_stable_frames=_integer(d, "idle_stable_frames", where),
            lost_face_seconds=_num(d, "lost_face_seconds", where),
            capture_timeout_seconds=_num(d, "capture_timeout_seconds", where),
            min_capture_interval_seconds=_num(d, "min_capture_interval_seconds", where),
            landmark_dedup_distance=_num(d, "landmark_dedup_distance", where),
            final_frame_count=_integer(d, "final_frame_count", where),
            required_buckets=list(required),
        )
        if cfg.idle_stable_frames < 1:
            raise ConfigError(f"{where}.idle_stable_frames: must be >= 1")
        for name in (
            "lost_face_seconds",
            "capture_timeout_seconds",
            "min_capture_interval_seconds",
        ):
            if getattr(cfg, name) < 0.0:
                raise ConfigError(f"{where}.{name}: must be >= 0")
        if cfg.landmark_dedup_distance < 0.0:
            raise ConfigError(f"{where}.landmark_dedup_distance: must be >= 0")
        if cfg.final_frame_count < 1:
            raise ConfigError(f"{where}.final_frame_count: must be >= 1")
        return cfg


@dataclass(frozen=True)
class EnrollConfig:
    buckets: list[BucketConfig]
    session: SessionConfig

    @staticmethod
    def from_dict(d: Any) -> EnrollConfig:
        where = "enroll"
        _check_keys(d, {"buckets", "session"}, {"buckets", "session"}, where)
        raw = d["buckets"]
        if not isinstance(raw, list) or not raw:
            raise ConfigError(f"{where}.buckets: expected a non-empty list")
        buckets = [BucketConfig.from_dict(b, i) for i, b in enumerate(raw)]
        names = {b.name for b in buckets}
        if len(names) != len(buckets):
            raise ConfigError(f"{where}.buckets: duplicate bucket names")
        session = SessionConfig.from_dict(d["session"], names)
        return EnrollConfig(buckets=buckets, session=session)


@dataclass(frozen=True)
class PoseCaptureConfig:
    side_min_abs_yaw_deg: float = 25.0
    side_min_nose_offset_ratio: float = 0.0
    vertical_min_abs_pitch_deg: float = 20.0

    @staticmethod
    def from_dict(d: Any) -> PoseCaptureConfig:
        where = "video_validation.pose_capture"
        keys = {
            "side_min_abs_yaw_deg",
            "side_min_nose_offset_ratio",
            "vertical_min_abs_pitch_deg",
        }
        _check_keys(d, keys, set(), where)
        cfg = PoseCaptureConfig(
            side_min_abs_yaw_deg=_num(d, "side_min_abs_yaw_deg", where, default=25.0),
            side_min_nose_offset_ratio=_num(d, "side_min_nose_offset_ratio", where, default=0.0),
            vertical_min_abs_pitch_deg=_num(d, "vertical_min_abs_pitch_deg", where, default=20.0),
        )
        if cfg.side_min_abs_yaw_deg < 0.0:
            raise ConfigError(f"{where}.side_min_abs_yaw_deg: must be >= 0")
        if cfg.side_min_nose_offset_ratio < 0.0:
            raise ConfigError(f"{where}.side_min_nose_offset_ratio: must be >= 0")
        if cfg.vertical_min_abs_pitch_deg < 0.0:
            raise ConfigError(f"{where}.vertical_min_abs_pitch_deg: must be >= 0")
        return cfg


@dataclass(frozen=True)
class VideoValidationConfig:
    pose_capture: PoseCaptureConfig = field(default_factory=PoseCaptureConfig)

    @staticmethod
    def from_dict(d: Any) -> VideoValidationConfig:
        where = "video_validation"
        _check_keys(d, {"pose_capture"}, set(), where)
        return VideoValidationConfig(
            pose_capture=PoseCaptureConfig.from_dict(d.get("pose_capture", {}))
        )


@dataclass(frozen=True)
class EmbedConfig:
    """Face embedding (ArcFace/MobileFaceNet) and recognition-match thresholds."""

    model_path: str = "models/w600k_mbf.onnx"
    model_name: str = "w600k_mbf"
    providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    intra_op_threads: int = 0
    # Acceptance thresholds for match_templates: a query is accepted only when the
    # top subject's best cosine >= min_similarity AND it beats the runner-up by
    # min_margin. Starting values, unverified until Phase 5.
    match_min_similarity: float = 0.35
    match_min_margin: float = 0.05

    @staticmethod
    def from_dict(d: Any) -> EmbedConfig:
        where = "embed"
        keys = {
            "model_path",
            "model_name",
            "providers",
            "intra_op_threads",
            "match_min_similarity",
            "match_min_margin",
        }
        _check_keys(d, keys, set(), where)
        cfg = EmbedConfig(
            model_path=_text(d, "model_path", where, default="models/w600k_mbf.onnx"),
            model_name=_text(d, "model_name", where, default="w600k_mbf"),
            providers=_text_list(d, "providers", where, default=["CPUExecutionProvider"]),
            intra_op_threads=_integer(d, "intra_op_threads", where, default=0),
            match_min_similarity=_num(d, "match_min_similarity", where, default=0.35),
            match_min_margin=_num(d, "match_min_margin", where, default=0.05),
        )
        if not -1.0 <= cfg.match_min_similarity <= 1.0:
            raise ConfigError(f"{where}.match_min_similarity: must be in [-1, 1]")
        # Cosine scores are in [-1, 1], so a margin can never exceed 2.0; a
        # larger value would make every match fail forever.
        if not 0.0 <= cfg.match_min_margin <= 2.0:
            raise ConfigError(f"{where}.match_min_margin: must be in [0, 2]")
        if cfg.intra_op_threads < 0:
            raise ConfigError(f"{where}.intra_op_threads: must be >= 0")
        if not cfg.model_path.strip():
            raise ConfigError(f"{where}.model_path: must not be empty")
        if not cfg.model_name.strip():
            raise ConfigError(f"{where}.model_name: must not be empty")
        return cfg


@dataclass(frozen=True)
class StoreConfig:
    """Where enrolled face templates are persisted.

    `sqlite` is the local default (a single file, no server). `memory` keeps
    everything in RAM for tests. Qdrant can be added as a backend later without
    touching callers, which is why this is an enum-like string, not a bool.
    """

    backend: str = "sqlite"
    path: str = "data/templates.db"

    @staticmethod
    def from_dict(d: Any) -> StoreConfig:
        where = "store"
        _check_keys(d, {"backend", "path"}, set(), where)
        cfg = StoreConfig(
            backend=_text(d, "backend", where, default="sqlite"),
            path=_text(d, "path", where, default="data/templates.db"),
        )
        if cfg.backend not in ("sqlite", "memory"):
            raise ConfigError(f"{where}.backend: must be 'sqlite' or 'memory', got {cfg.backend!r}")
        if cfg.backend == "sqlite" and not cfg.path.strip():
            raise ConfigError(f"{where}.path: must not be empty for the sqlite backend")
        return cfg


@dataclass(frozen=True)
class RosterConfig:
    """Where student roster metadata is persisted.

    Separate file from the template store: one holds descriptive metadata, the
    other biometric vectors. Same enum-like `backend` so a server DB can be
    swapped in later without touching callers.
    """

    backend: str = "sqlite"
    path: str = "data/roster.db"

    @staticmethod
    def from_dict(d: Any) -> RosterConfig:
        where = "roster"
        _check_keys(d, {"backend", "path"}, set(), where)
        cfg = RosterConfig(
            backend=_text(d, "backend", where, default="sqlite"),
            path=_text(d, "path", where, default="data/roster.db"),
        )
        if cfg.backend not in ("sqlite", "memory"):
            raise ConfigError(f"{where}.backend: must be 'sqlite' or 'memory', got {cfg.backend!r}")
        if cfg.backend == "sqlite" and not cfg.path.strip():
            raise ConfigError(f"{where}.path: must not be empty for the sqlite backend")
        return cfg


@dataclass(frozen=True)
class AttendanceConfig:
    """Where per-trip attendance (boarded/alighted) is persisted.

    Ephemeral trip data, reset each trip, kept in its own file so clearing it
    never risks the roster or the templates. Same enum-like `backend`.
    """

    backend: str = "sqlite"
    path: str = "data/attendance.db"

    @staticmethod
    def from_dict(d: Any) -> AttendanceConfig:
        where = "attendance"
        _check_keys(d, {"backend", "path"}, set(), where)
        cfg = AttendanceConfig(
            backend=_text(d, "backend", where, default="sqlite"),
            path=_text(d, "path", where, default="data/attendance.db"),
        )
        if cfg.backend not in ("sqlite", "memory"):
            raise ConfigError(f"{where}.backend: must be 'sqlite' or 'memory', got {cfg.backend!r}")
        if cfg.backend == "sqlite" and not cfg.path.strip():
            raise ConfigError(f"{where}.path: must not be empty for the sqlite backend")
        return cfg


@dataclass(frozen=True)
class TrackerConfig:
    """Temporal tracking + identity voting for live recognition.

    A single frame's match is noisy; without smoothing the displayed name would
    flicker. Faces are tracked across frames by box overlap, and each track's
    identity is a majority vote over a short window, so a name only appears once
    it is confirmed over several frames.
    """

    iou_match_threshold: float = 0.3
    max_age_frames: int = 15
    vote_window: int = 7
    min_votes: int = 3

    @staticmethod
    def from_dict(d: Any) -> TrackerConfig:
        where = "recognize.tracker"
        keys = {"iou_match_threshold", "max_age_frames", "vote_window", "min_votes"}
        _check_keys(d, keys, set(), where)
        cfg = TrackerConfig(
            iou_match_threshold=_num(d, "iou_match_threshold", where, default=0.3),
            max_age_frames=_integer(d, "max_age_frames", where, default=15),
            vote_window=_integer(d, "vote_window", where, default=7),
            min_votes=_integer(d, "min_votes", where, default=3),
        )
        if not 0.0 < cfg.iou_match_threshold <= 1.0:
            raise ConfigError(f"{where}.iou_match_threshold: must be in (0, 1]")
        if cfg.max_age_frames < 1:
            raise ConfigError(f"{where}.max_age_frames: must be >= 1")
        if cfg.vote_window < 1:
            raise ConfigError(f"{where}.vote_window: must be >= 1")
        if not 1 <= cfg.min_votes <= cfg.vote_window:
            raise ConfigError(f"{where}.min_votes: must be in [1, vote_window]")
        return cfg


@dataclass(frozen=True)
class RecognizeConfig:
    """Live multi-face recognition against the enrolled templates."""

    min_det_score: float = 0.6
    min_face_size_ratio: float = (
        0.06  # lower than enroll: recognize passers-by, not just kiosk users
    )
    recognize_every_n: int = 1  # embed every Nth processed frame per face (perf throttle)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    @staticmethod
    def from_dict(d: Any) -> RecognizeConfig:
        where = "recognize"
        _check_keys(
            d,
            {"min_det_score", "min_face_size_ratio", "recognize_every_n", "tracker"},
            set(),
            where,
        )
        cfg = RecognizeConfig(
            min_det_score=_num(d, "min_det_score", where, default=0.6),
            min_face_size_ratio=_num(d, "min_face_size_ratio", where, default=0.06),
            recognize_every_n=_integer(d, "recognize_every_n", where, default=1),
            tracker=TrackerConfig.from_dict(d.get("tracker", {})),
        )
        if not 0.0 <= cfg.min_det_score <= 1.0:
            raise ConfigError(f"{where}.min_det_score: must be in [0, 1]")
        if cfg.min_face_size_ratio < 0.0:
            raise ConfigError(f"{where}.min_face_size_ratio: must be >= 0")
        if cfg.recognize_every_n < 1:
            raise ConfigError(f"{where}.recognize_every_n: must be >= 1")
        return cfg


def _as_number(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{where}: expected a number, got {v!r}")
    if not math.isfinite(float(v)):
        raise ConfigError(f"{where}: must be finite, got {v!r}")
    return float(v)


def _range_pair(v: Any, where: str) -> tuple[float, float]:
    """Parse a [min, max] pair, enforcing min <= max."""
    if not isinstance(v, list) or len(v) != 2:
        raise ConfigError(f"{where}: expected [min, max]")
    lo = _as_number(v[0], f"{where}[0]")
    hi = _as_number(v[1], f"{where}[1]")
    if lo > hi:
        raise ConfigError(f"{where}: min ({lo}) must be <= max ({hi})")
    return lo, hi


@dataclass(frozen=True)
class GuideConfig:
    """On-screen face placement target (the "put your face in the circle" oval).

    All lengths are fractions in [0, 1]. Center coordinates are fractions of the
    frame width/height; the radii are fractions of the SHORTER frame dimension,
    so equal radii render as a true circle in pixels rather than an ellipse
    stretched by the 16:9 aspect ratio.
    """

    enabled: bool
    center_x: float
    center_y: float
    radius_x: float
    radius_y: float
    fill_min: float  # face box min side / guide min diameter, lower bound
    fill_max: float  # ...upper bound (too close)
    center_tolerance: float  # allowed face-center offset, fraction of min(frame)

    @staticmethod
    def from_dict(d: Any) -> GuideConfig:
        where = "guide"
        keys = {
            "enabled",
            "center_x",
            "center_y",
            "radius_x",
            "radius_y",
            "fill_min",
            "fill_max",
            "center_tolerance",
        }
        _check_keys(d, keys, keys, where)

        def fraction(key: str) -> float:
            v = _num(d, key, where)
            if not 0.0 <= v <= 1.0:
                raise ConfigError(f"{where}.{key}: must be in [0, 1], got {v}")
            return v

        def positive(key: str) -> float:
            # fill ratios compare face size to the guide and can legitimately
            # exceed 1.0 (a well-placed face may be a little larger than the
            # guide's inner diameter), so they are bounded below, not above.
            v = _num(d, key, where)
            if v <= 0.0:
                raise ConfigError(f"{where}.{key}: must be > 0, got {v}")
            return v

        cfg = GuideConfig(
            enabled=_boolean(d, "enabled", where),
            center_x=fraction("center_x"),
            center_y=fraction("center_y"),
            radius_x=fraction("radius_x"),
            radius_y=fraction("radius_y"),
            fill_min=positive("fill_min"),
            fill_max=positive("fill_max"),
            center_tolerance=fraction("center_tolerance"),
        )
        if cfg.radius_x <= 0.0 or cfg.radius_y <= 0.0:
            raise ConfigError(f"{where}: radius_x and radius_y must be > 0")
        if cfg.fill_min >= cfg.fill_max:
            raise ConfigError(
                f"{where}: fill_min ({cfg.fill_min}) must be < fill_max ({cfg.fill_max})"
            )
        return cfg


@dataclass(frozen=True)
class AppConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detector: DetectorConfig | None = None
    quality: QualityConfig | None = None
    pose: PoseConfig | None = None
    enroll: EnrollConfig | None = None
    guide: GuideConfig | None = None
    video_validation: VideoValidationConfig = field(default_factory=VideoValidationConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    roster: RosterConfig = field(default_factory=RosterConfig)
    attendance: AttendanceConfig = field(default_factory=AttendanceConfig)
    recognize: RecognizeConfig = field(default_factory=RecognizeConfig)
    root: Path = PROJECT_ROOT

    def resolve_path(self, relative: str) -> Path:
        """Resolve a config-declared relative path against the project root.

        Deliberately independent of where the config file lives, so that
        `--config /somewhere/else/experiment.yaml` still finds `models/`.
        """
        p = Path(relative)
        return p if p.is_absolute() else (self.root / p)


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        data = {}

    _check_keys(
        data,
        {
            "capture",
            "detector",
            "quality",
            "pose",
            "enroll",
            "guide",
            "video_validation",
            "embed",
            "store",
            "roster",
            "attendance",
            "recognize",
        },
        {"detector", "quality", "pose", "enroll", "guide"},
        "config root",
    )

    return AppConfig(
        capture=CaptureConfig.from_dict(data.get("capture", {})),
        detector=DetectorConfig.from_dict(data["detector"]),
        quality=QualityConfig.from_dict(data["quality"]),
        pose=PoseConfig.from_dict(data["pose"]),
        enroll=EnrollConfig.from_dict(data["enroll"]),
        guide=GuideConfig.from_dict(data["guide"]),
        video_validation=VideoValidationConfig.from_dict(data.get("video_validation", {})),
        embed=EmbedConfig.from_dict(data.get("embed", {})),
        store=StoreConfig.from_dict(data.get("store", {})),
        roster=RosterConfig.from_dict(data.get("roster", {})),
        attendance=AttendanceConfig.from_dict(data.get("attendance", {})),
        recognize=RecognizeConfig.from_dict(data.get("recognize", {})),
        root=PROJECT_ROOT,
    )
