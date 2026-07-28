"""Synchronous video-level validation for face enrollment uploads.

The frame-level pipeline already knows how to reject a single bad frame. This
module adds the policy for a whole uploaded clip: metadata checks, sparse frame
sampling, pose coverage, selected-frame persistence, and API-friendly errors.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import cv2

from face_validation.capture.base import FrameSource
from face_validation.capture.video_file import VideoFileSource
from face_validation.config import AppConfig
from face_validation.embed.align import align_face
from face_validation.embed.template import TemplateBuildInput, build_multi_vector_template
from face_validation.enroll.buckets import NO_BUCKET, BucketSet
from face_validation.enroll.collector import BucketCollector, CapturedFrame
from face_validation.enroll.selector import select_frames
from face_validation.pipeline import FrameResult, ValidationPipeline
from face_validation.store.sqlite_store import FaceSampleWrite
from face_validation.types import LMK_LEFT_EYE, LMK_NOSE, LMK_RIGHT_EYE


class FrameProcessor(Protocol):
    @property
    def buckets(self) -> BucketSet: ...

    def process(self, frame) -> FrameResult: ...


def _jpeg_bytes(image) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("failed to encode retained video face sample as JPEG")
    return encoded.tobytes()


@dataclass(frozen=True)
class VideoValidationSettings:
    min_duration_seconds: float = 5.0
    max_duration_seconds: float = 25.0
    min_width: int = 480
    min_height: int = 480
    min_fps: float = 10.0
    sample_fps: float = 3.0
    min_face_presence_ratio: float = 0.70
    max_multiple_face_ratio: float = 0.10
    side_min_abs_yaw_deg: float = 25.0
    side_min_nose_offset_ratio: float = 0.0
    vertical_min_abs_pitch_deg: float = 20.0
    required_buckets: tuple[str, ...] = ("FRONTAL", "LEFT", "RIGHT")
    output_dir: Path = Path("data") / "validated_frames"
    selected_image_extension: str = ".jpg"
    selected_jpeg_quality: int = 92


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    format: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "high"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SelectedFrame:
    angle: str
    score: float
    timestamp_ms: int
    image_id: str
    image_path: str
    aligned_image_id: str
    aligned_image_path: str
    bbox: dict[str, float]
    pose: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AngleCoverage:
    required: list[str]
    found: list[str]
    missing: list[str]
    optional_found: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EnrolledTemplate:
    """Summary of the face template built (and maybe persisted) from a video."""

    subject_id: str | None
    model_name: str
    embedding_dim: int
    vector_count: int
    angles: list[str]
    persisted: bool

    def to_dict(self) -> dict:
        return {
            "subjectId": self.subject_id,
            "modelName": self.model_name,
            "embeddingDim": self.embedding_dim,
            "vectorCount": self.vector_count,
            "angles": list(self.angles),
            "persisted": self.persisted,
        }


@dataclass(frozen=True)
class VideoValidationResult:
    request_id: str
    passed: bool
    quality_score: float
    summary: str
    metadata: VideoMetadata | None
    selected_frames: list[SelectedFrame] = field(default_factory=list)
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    angle_coverage: AngleCoverage | None = None
    stats: dict[str, float | int] = field(default_factory=dict)
    enrolled_template: EnrolledTemplate | None = None

    def to_dict(self) -> dict:
        return {
            "requestId": self.request_id,
            "passed": self.passed,
            "qualityScore": self.quality_score,
            "summary": self.summary,
            "metadata": self.metadata.to_dict() if self.metadata is not None else None,
            "selectedFrames": [f.to_dict() for f in self.selected_frames],
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "angleCoverage": (
                self.angle_coverage.to_dict() if self.angle_coverage is not None else None
            ),
            "stats": dict(self.stats),
            "enrolledTemplate": (
                self.enrolled_template.to_dict() if self.enrolled_template is not None else None
            ),
        }


def inspect_video(path: str | Path) -> VideoMetadata:
    """Read container metadata with OpenCV.

    Raises RuntimeError when the file cannot be opened at all. Soft metadata
    problems, such as a missing FPS, are normalized so validation can still run.
    """

    video_path = Path(path)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video file: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if 1.0 <= raw_fps <= 240.0 else 30.0
        duration = float(frame_count / fps) if frame_count > 0 else 0.0
        return VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            frame_count=max(0, frame_count),
            duration_seconds=duration,
            format=video_path.suffix.lower().lstrip("."),
        )
    finally:
        cap.release()


class FaceVideoValidationService:
    def __init__(
        self,
        cfg: AppConfig,
        settings: VideoValidationSettings | None = None,
        *,
        pipeline_factory=None,
        embedder=None,
        store=None,
    ) -> None:
        self._cfg = cfg
        self._settings = settings or VideoValidationSettings()
        self._pipeline_factory = pipeline_factory or self._default_pipeline_factory
        # Both optional: without an embedder the service only validates (Phase 3
        # behavior); with one it also builds a multi-vector template, and with a
        # store it persists that template when the video passes.
        self._embedder = embedder
        self._store = store

    def validate_file(
        self, path: str | Path, *, request_id: str | None = None, subject_id: str | None = None
    ) -> VideoValidationResult:
        request_id = request_id or _new_request_id()
        try:
            metadata = inspect_video(path)
        except RuntimeError as exc:
            return VideoValidationResult(
                request_id=request_id,
                passed=False,
                quality_score=0.0,
                summary="Video cannot be read.",
                metadata=None,
                errors=[
                    ValidationIssue(
                        code="VIDEO_UNREADABLE",
                        message=str(exc),
                        severity="critical",
                    )
                ],
            )

        source = VideoFileSource(path, loop=False, mirror=False)
        processor = self._pipeline_factory()
        return self.validate_stream(
            source,
            metadata,
            processor=processor,
            request_id=request_id,
            subject_id=subject_id,
        )

    def validate_stream(
        self,
        source: FrameSource,
        metadata: VideoMetadata,
        *,
        processor: FrameProcessor,
        request_id: str | None = None,
        subject_id: str | None = None,
    ) -> VideoValidationResult:
        request_id = request_id or _new_request_id()
        settings = self._settings
        if self._cfg.enroll is None:
            raise ValueError("AppConfig is missing enroll section")
        errors = _metadata_errors(metadata, settings)
        warnings: list[ValidationIssue] = []

        collector = BucketCollector(processor.buckets, self._cfg.enroll.session)
        sampled = 0
        processed_total = 0
        face_frames = 0
        multi_face_frames = 0
        accepted_frames = 0
        pose_filtered_frames = 0
        pose_filtered_by_bucket: dict[str, int] = {}
        gate_failures: dict[str, int] = {}
        brightness_fail_values: list[float] = []
        sample_every = max(1, round(metadata.fps / max(0.1, settings.sample_fps)))

        try:
            with source:
                while True:
                    frame = source.read()
                    if frame is None:
                        break
                    processed_total += 1
                    if frame.index % sample_every != 0:
                        continue

                    sampled += 1
                    result = processor.process(frame)
                    if result.primary is not None:
                        face_frames += 1
                    if len(result.faces) > 1:
                        multi_face_frames += 1

                    if result.report is not None:
                        for gate in result.report.gates:
                            if not gate.passed:
                                gate_failures[gate.name] = gate_failures.get(gate.name, 0) + 1
                                if gate.name == "brightness":
                                    brightness_fail_values.append(gate.value)

                    if result.accepted and result.primary is not None:
                        accepted_frames += 1
                    if (
                        result.accepted
                        and result.primary is not None
                        and result.pose is not None
                        and result.bucket != NO_BUCKET
                    ):
                        if not _pose_deep_enough_for_capture(
                            result,
                            settings.side_min_abs_yaw_deg,
                            settings.side_min_nose_offset_ratio,
                            settings.vertical_min_abs_pitch_deg,
                        ):
                            pose_filtered_frames += 1
                            pose_filtered_by_bucket[result.bucket] = (
                                pose_filtered_by_bucket.get(result.bucket, 0) + 1
                            )
                            continue
                        collector.try_capture(
                            CapturedFrame(
                                image=result.frame.image.copy(),
                                landmarks=result.primary.landmarks.copy(),
                                bbox=result.primary.bbox,
                                bucket=result.bucket,
                                score=result.score,
                                timestamp=result.frame.timestamp,
                                pose=result.pose,
                            )
                        )
        except RuntimeError as exc:
            errors.append(
                ValidationIssue(
                    code="VIDEO_UNREADABLE",
                    message=str(exc),
                    severity="critical",
                )
            )

        captured = collector.all_captured()
        selected = select_frames(captured, self._cfg.enroll.session.final_frame_count)
        selected_frames = self._write_selected_frames(request_id, selected)
        coverage = _angle_coverage(selected, settings.required_buckets)

        errors.extend(
            _video_content_errors(
                sampled=sampled,
                face_frames=face_frames,
                multi_face_frames=multi_face_frames,
                selected=selected,
                coverage=coverage,
                gate_failures=gate_failures,
                brightness_fail_values=brightness_fail_values,
                pose_filtered_by_bucket=pose_filtered_by_bucket,
                settings=settings,
            )
        )
        warnings.extend(_coverage_warnings(coverage))

        stats = {
            "processedFrames": processed_total,
            "sampledFrames": sampled,
            "faceFrames": face_frames,
            "acceptedFrames": accepted_frames,
            "poseFilteredFrames": pose_filtered_frames,
            "multipleFaceFrames": multi_face_frames,
            "sampleEveryFrames": sample_every,
        }
        score = _quality_score(selected, sampled, face_frames, coverage)
        passed = not errors
        enrolled = self._enroll(subject_id, request_id, selected, passed=passed)
        return VideoValidationResult(
            request_id=request_id,
            passed=passed,
            quality_score=score,
            summary=_summary(passed, warnings),
            metadata=metadata,
            selected_frames=selected_frames,
            errors=errors,
            warnings=warnings,
            angle_coverage=coverage,
            stats=stats,
            enrolled_template=enrolled,
        )

    def _default_pipeline_factory(self) -> ValidationPipeline:
        return ValidationPipeline(self._cfg, force_full_metrics=True)

    def _enroll(
        self,
        subject_id: str | None,
        request_id: str,
        selected: list[CapturedFrame],
        *,
        passed: bool,
    ) -> EnrolledTemplate | None:
        """Embed the selected frames into a multi-vector template.

        Persistence is gated on `passed` and a real `subject_id`: a video that
        failed validation must never overwrite a good enrolled template, and a
        validate-only request (no subject) is embedded for reporting but not
        stored. The template's own subject_id falls back to request_id so the
        object is always well-formed even when not persisted.
        """
        if self._embedder is None or not selected:
            return None

        frames = [
            TemplateBuildInput(
                image=frame.image,
                landmarks=frame.landmarks,
                angle=_bucket_to_angle(frame.bucket),
                quality_score=float(frame.score),
                timestamp_ms=int(round(frame.timestamp * 1000)),
            )
            for frame in selected
        ]
        template = build_multi_vector_template(subject_id or request_id, frames, self._embedder)

        persisted = False
        if passed and subject_id and self._store is not None:
            replace_with_samples = getattr(self._store, "replace_with_samples", None)
            if callable(replace_with_samples):
                samples = []
                for index, frame in enumerate(selected):
                    aligned = align_face(frame.image, frame.landmarks)
                    clipped = frame.bbox.clipped_to(
                        int(frame.image.shape[1]), int(frame.image.shape[0])
                    )
                    x1, y1, x2, y2 = clipped.as_int_tuple()
                    crop = frame.image[y1:y2, x1:x2]
                    if not crop.size:
                        crop = aligned
                    samples.append(
                        FaceSampleWrite(
                            crop_jpeg=_jpeg_bytes(crop),
                            aligned_jpeg=_jpeg_bytes(aligned),
                            pose=_bucket_to_angle(frame.bucket),
                            quality_score=float(frame.score),
                            source_filename=f"{request_id}_{index:02d}.jpg",
                            captured_at_ms=int(round(frame.timestamp * 1000)),
                        )
                    )
                replace_with_samples(template, samples)
            else:
                self._store.upsert(template)
            persisted = True

        return EnrolledTemplate(
            subject_id=subject_id,
            model_name=template.model_name,
            embedding_dim=template.embedding_dim,
            vector_count=len(template.vectors),
            angles=[v.angle for v in template.vectors],
            persisted=persisted,
        )

    def _write_selected_frames(
        self, request_id: str, selected: list[CapturedFrame]
    ) -> list[SelectedFrame]:
        output_dir = self._settings.output_dir / request_id
        if selected:
            output_dir.mkdir(parents=True, exist_ok=True)

        out: list[SelectedFrame] = []
        for i, frame in enumerate(selected):
            angle = _bucket_to_angle(frame.bucket)
            image_id = (
                f"{request_id}_{i:02d}_{frame.bucket.lower()}_"
                f"{int(round(frame.timestamp * 1000)):06d}"
            )
            path = output_dir / f"{image_id}{self._settings.selected_image_extension}"
            aligned_image_id = f"{image_id}_aligned"
            aligned_path = output_dir / (
                f"{aligned_image_id}{self._settings.selected_image_extension}"
            )
            cv2.imwrite(
                str(path),
                frame.image,
                [cv2.IMWRITE_JPEG_QUALITY, self._settings.selected_jpeg_quality],
            )
            aligned = align_face(frame.image, frame.landmarks)
            cv2.imwrite(
                str(aligned_path),
                aligned,
                [cv2.IMWRITE_JPEG_QUALITY, self._settings.selected_jpeg_quality],
            )
            out.append(
                SelectedFrame(
                    angle=angle,
                    score=round(float(frame.score) * 100.0, 2),
                    timestamp_ms=int(round(frame.timestamp * 1000)),
                    image_id=image_id,
                    image_path=str(path),
                    aligned_image_id=aligned_image_id,
                    aligned_image_path=str(aligned_path),
                    bbox={
                        "x1": float(frame.bbox.x1),
                        "y1": float(frame.bbox.y1),
                        "x2": float(frame.bbox.x2),
                        "y2": float(frame.bbox.y2),
                    },
                    pose={
                        "yaw": float(frame.pose.yaw),
                        "pitch": float(frame.pose.pitch),
                        "roll": float(frame.pose.roll),
                    },
                )
            )
        return out


def _metadata_errors(
    metadata: VideoMetadata, settings: VideoValidationSettings
) -> list[ValidationIssue]:
    errors: list[ValidationIssue] = []
    if metadata.frame_count <= 0:
        errors.append(ValidationIssue("VIDEO_EMPTY", "Video has no readable frames.", "critical"))
    if metadata.duration_seconds < settings.min_duration_seconds:
        errors.append(
            ValidationIssue(
                "VIDEO_TOO_SHORT",
                (
                    f"Video duration must be at least {settings.min_duration_seconds:.1f}s; "
                    f"got {metadata.duration_seconds:.1f}s."
                ),
            )
        )
    if metadata.duration_seconds > settings.max_duration_seconds:
        errors.append(
            ValidationIssue(
                "VIDEO_TOO_LONG",
                (
                    f"Video duration must be at most {settings.max_duration_seconds:.1f}s; "
                    f"got {metadata.duration_seconds:.1f}s."
                ),
            )
        )
    if metadata.width < settings.min_width or metadata.height < settings.min_height:
        errors.append(
            ValidationIssue(
                "RESOLUTION_TOO_LOW",
                (
                    f"Video resolution must be at least {settings.min_width}x"
                    f"{settings.min_height}; got {metadata.width}x{metadata.height}."
                ),
            )
        )
    if metadata.fps < settings.min_fps:
        errors.append(
            ValidationIssue(
                "FPS_TOO_LOW",
                f"Video FPS must be at least {settings.min_fps:.1f}; got {metadata.fps:.1f}.",
                "medium",
            )
        )
    return errors


def _video_content_errors(
    *,
    sampled: int,
    face_frames: int,
    multi_face_frames: int,
    selected: list[CapturedFrame],
    coverage: AngleCoverage,
    gate_failures: dict[str, int],
    brightness_fail_values: list[float],
    pose_filtered_by_bucket: dict[str, int],
    settings: VideoValidationSettings,
) -> list[ValidationIssue]:
    errors: list[ValidationIssue] = []
    if sampled <= 0:
        return [ValidationIssue("VIDEO_EMPTY", "No frames were sampled.", "critical")]

    if face_frames == 0:
        errors.append(ValidationIssue("FACE_NOT_FOUND", "No face was detected in sampled frames."))
    else:
        presence = face_frames / sampled
        if presence < settings.min_face_presence_ratio:
            errors.append(
                ValidationIssue(
                    "FACE_NOT_STABLE",
                    (
                        "Face must be visible in at least "
                        f"{settings.min_face_presence_ratio:.0%} of sampled frames; "
                        f"got {presence:.0%}."
                    ),
                )
            )

    if multi_face_frames / sampled > settings.max_multiple_face_ratio:
        errors.append(
            ValidationIssue(
                "MULTIPLE_FACES",
                "More than one face appears too often in the video.",
            )
        )

    if not selected:
        errors.append(
            ValidationIssue(
                "NO_QUALITY_FRAME_FOUND",
                "No sampled frame passed face quality gates.",
            )
        )

    for missing in coverage.missing:
        code = {
            "FRONTAL": "MISSING_FRONT_FACE",
            "LEFT": "MISSING_LEFT_FACE_ANGLE",
            "RIGHT": "MISSING_RIGHT_FACE_ANGLE",
        }.get(missing, f"MISSING_{missing}_FACE_ANGLE")
        errors.append(
            ValidationIssue(
                code=code,
                message=_missing_bucket_message(missing, pose_filtered_by_bucket),
            )
        )

    errors.extend(_dominant_gate_errors(gate_failures, brightness_fail_values, sampled))
    return _dedupe_issues(errors)


def _missing_bucket_message(missing: str, pose_filtered_by_bucket: dict[str, int]) -> str:
    filtered = pose_filtered_by_bucket.get(missing, 0)
    if filtered:
        return (
            f"No quality frame was selected for {missing}; {filtered} accepted "
            "candidate(s) were too close to the frontal pose."
        )
    return f"No quality frame was selected for {missing}."


def _pose_deep_enough_for_capture(
    result: FrameResult,
    side_min_abs_yaw_deg: float,
    side_min_nose_offset_ratio: float,
    vertical_min_abs_pitch_deg: float,
) -> bool:
    """Require non-frontal poses to be well inside their configured bucket.

    Bucket assignment answers "is this pose in LEFT?". Capture is more
    selective: side buckets must clear a configured yaw threshold, while
    vertical buckets must clear a configured pitch threshold.
    """

    if result.pose is None or result.bucket in (NO_BUCKET, "FRONTAL"):
        return True
    if result.bucket not in {"LEFT", "RIGHT", "UP", "DOWN"}:
        return True

    if result.bucket in {"LEFT", "RIGHT"}:
        if abs(result.pose.yaw) < side_min_abs_yaw_deg:
            return False
        if side_min_nose_offset_ratio <= 0.0:
            return True
        offset = _nose_x_offset_ratio(result)
        if result.bucket == "RIGHT":
            return offset >= side_min_nose_offset_ratio
        return offset <= -side_min_nose_offset_ratio
    return abs(result.pose.pitch) >= vertical_min_abs_pitch_deg


def _nose_x_offset_ratio(result: FrameResult) -> float:
    if result.primary is None or result.primary.interocular < 1e-3:
        return 0.0
    landmarks = result.primary.landmarks
    eye_mid_x = 0.5 * (float(landmarks[LMK_LEFT_EYE][0]) + float(landmarks[LMK_RIGHT_EYE][0]))
    nose_x = float(landmarks[LMK_NOSE][0])
    return (nose_x - eye_mid_x) / result.primary.interocular


def _dominant_gate_errors(
    gate_failures: dict[str, int], brightness_values: list[float], sampled: int
) -> list[ValidationIssue]:
    errors: list[ValidationIssue] = []
    threshold = max(2, int(round(sampled * 0.20)))
    for gate, count in sorted(gate_failures.items()):
        if count < threshold:
            continue
        if gate == "face_count":
            continue
        if gate == "det_score":
            errors.append(ValidationIssue("LOW_CONFIDENCE", "Face detector confidence is low."))
        elif gate == "face_size":
            errors.append(ValidationIssue("FACE_TOO_SMALL", "Face is too small in many frames."))
        elif gate == "in_frame":
            errors.append(
                ValidationIssue("FACE_OUT_OF_FRAME", "Face is near or outside frame edges.")
            )
        elif gate == "roll":
            errors.append(ValidationIssue("FACE_ROLL_TOO_HIGH", "Head roll is too high."))
        elif gate == "motion":
            errors.append(ValidationIssue("CAMERA_OR_SUBJECT_MOVING", "Face motion is too high."))
        elif gate == "sharpness":
            errors.append(ValidationIssue("FACE_BLURRY", "Face is blurry in many frames."))
        elif gate == "brightness":
            avg = sum(brightness_values) / max(1, len(brightness_values))
            code = "FACE_TOO_DARK" if avg < 95.0 else "FACE_TOO_BRIGHT"
            errors.append(ValidationIssue(code, "Face lighting is outside the accepted range."))
    return errors


def _coverage_warnings(coverage: AngleCoverage) -> list[ValidationIssue]:
    warnings: list[ValidationIssue] = []
    if "UP" not in coverage.optional_found:
        warnings.append(
            ValidationIssue("MISSING_UP_FACE_ANGLE", "No quality upward angle frame.", "low")
        )
    if "DOWN" not in coverage.optional_found:
        warnings.append(
            ValidationIssue("MISSING_DOWN_FACE_ANGLE", "No quality downward angle frame.", "low")
        )
    return warnings


def _angle_coverage(
    selected: list[CapturedFrame], required_buckets: tuple[str, ...]
) -> AngleCoverage:
    found_set = {f.bucket for f in selected}
    required = list(required_buckets)
    optional = sorted(found_set - set(required))
    return AngleCoverage(
        required=required,
        found=sorted(found_set & set(required)),
        missing=[name for name in required if name not in found_set],
        optional_found=optional,
    )


def _quality_score(
    selected: list[CapturedFrame],
    sampled: int,
    face_frames: int,
    coverage: AngleCoverage,
) -> float:
    if sampled <= 0:
        return 0.0
    avg_frame_score = (
        sum(float(frame.score) for frame in selected) / len(selected) if selected else 0.0
    )
    presence = min(1.0, face_frames / sampled)
    coverage_score = len(coverage.found) / max(1, len(coverage.required))
    total = 100.0 * (0.50 * avg_frame_score + 0.25 * presence + 0.25 * coverage_score)
    return round(max(0.0, min(100.0, total)), 2)


def _bucket_to_angle(bucket: str) -> str:
    return {
        "FRONTAL": "front",
        "LEFT": "left",
        "RIGHT": "right",
        "UP": "slightly_up",
        "DOWN": "slightly_down",
    }.get(bucket, bucket.lower())


def _summary(passed: bool, warnings: list[ValidationIssue]) -> str:
    if passed and warnings:
        return "Video is good enough for face enrollment, with minor warnings."
    if passed:
        return "Video is good enough for face enrollment."
    return "Video is not good enough for face enrollment."


def _dedupe_issues(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    seen: set[str] = set()
    out: list[ValidationIssue] = []
    for issue in issues:
        if issue.code in seen:
            continue
        seen.add(issue.code)
        out.append(issue)
    return out


def _new_request_id() -> str:
    return f"fv_{int(time.time() * 1000)}"
