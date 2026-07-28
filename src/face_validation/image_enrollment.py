"""Enroll a student's face template from one or more still images.

The counterpart to `video_validation`: instead of sampling a clip, the caller
uploads a handful of photos. Each image is run through the same quality pipeline
(so the bar for an enrollment photo matches an enrollment video frame), then the
accepted faces are embedded into one multi-vector template and persisted.

Per-image outcomes are reported individually — "image 2 had no face", "image 3
was too blurry" — so the mobile app can tell the user which photo to retake
rather than failing the whole batch opaquely.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from face_validation.config import AppConfig
from face_validation.embed.align import align_face
from face_validation.embed.template import TemplateBuildInput, build_multi_vector_template
from face_validation.pipeline import ValidationPipeline
from face_validation.store.sqlite_store import FaceSampleWrite
from face_validation.types import BBox, Frame
from face_validation.video_validation import EnrolledTemplate, _bucket_to_angle


@dataclass(frozen=True)
class ImageEnrollmentSettings:
    min_images: int = 1  # need at least this many usable faces to build a template
    max_images: int = 15  # reject batches larger than this


@dataclass(frozen=True)
class ImageOutcome:
    filename: str
    accepted: bool
    reason: str  # "" when accepted; else NO_FACE / MULTIPLE_FACES / LOW_QUALITY:<gate> / UNREADABLE
    angle: str  # bucket-derived angle when accepted
    quality_score: float

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "accepted": self.accepted,
            "reason": self.reason,
            "angle": self.angle,
            "qualityScore": self.quality_score,
        }


@dataclass(frozen=True)
class ImageEnrollmentResult:
    request_id: str
    subject_id: str | None
    passed: bool
    summary: str
    images: list[ImageOutcome] = field(default_factory=list)
    accepted_count: int = 0
    errors: list[str] = field(default_factory=list)
    enrolled_template: EnrolledTemplate | None = None

    def to_dict(self) -> dict:
        return {
            "requestId": self.request_id,
            "subjectId": self.subject_id,
            "passed": self.passed,
            "summary": self.summary,
            "images": [img.to_dict() for img in self.images],
            "acceptedCount": self.accepted_count,
            "errors": list(self.errors),
            "enrolledTemplate": (
                self.enrolled_template.to_dict() if self.enrolled_template is not None else None
            ),
        }


@dataclass(frozen=True)
class _AcceptedImage:
    build_input: TemplateBuildInput
    bbox: BBox


class ImageEnrollmentService:
    def __init__(
        self,
        cfg: AppConfig,
        settings: ImageEnrollmentSettings | None = None,
        *,
        pipeline_factory=None,
        embedder=None,
        store=None,
    ) -> None:
        self._cfg = cfg
        self._settings = settings or ImageEnrollmentSettings()
        self._pipeline_factory = pipeline_factory or (
            lambda: ValidationPipeline(cfg, force_full_metrics=True)
        )
        self._embedder = embedder
        self._store = store

    def enroll(
        self,
        images: list[tuple[str, np.ndarray | None]],
        subject_id: str | None,
        *,
        request_id: str | None = None,
    ) -> ImageEnrollmentResult:
        """Enroll from `(filename, bgr_image)` pairs.

        Persistence is gated exactly like the video path: a store write happens
        only when the batch produced a usable template AND a real subject_id is
        given, so a failed or anonymous batch never overwrites a good template.
        """
        request_id = request_id or f"img_{int(time.time() * 1000)}"

        if self._embedder is None:
            return ImageEnrollmentResult(
                request_id=request_id,
                subject_id=subject_id,
                passed=False,
                summary="Embedding is not configured on this server.",
                errors=["EMBEDDER_UNAVAILABLE"],
            )
        if not images:
            return ImageEnrollmentResult(
                request_id=request_id,
                subject_id=subject_id,
                passed=False,
                summary="No images were provided.",
                errors=["NO_IMAGES"],
            )
        if len(images) > self._settings.max_images:
            return ImageEnrollmentResult(
                request_id=request_id,
                subject_id=subject_id,
                passed=False,
                summary=f"Too many images (max {self._settings.max_images}).",
                errors=["TOO_MANY_IMAGES"],
            )

        pipeline = self._pipeline_factory()
        outcomes: list[ImageOutcome] = []
        build_inputs: list[TemplateBuildInput] = []
        accepted_images: list[_AcceptedImage] = []

        for i, (filename, image) in enumerate(images):
            outcome, accepted_image = self._evaluate_image(pipeline, i, filename, image)
            outcomes.append(outcome)
            if accepted_image is not None:
                accepted_images.append(accepted_image)
                build_inputs.append(accepted_image.build_input)

        accepted = len(build_inputs)
        errors: list[str] = []
        enrolled: EnrolledTemplate | None = None

        if accepted < self._settings.min_images:
            errors.append("NOT_ENOUGH_QUALITY_IMAGES")
            passed = False
        else:
            passed = True
            template = build_multi_vector_template(
                subject_id or request_id, build_inputs, self._embedder
            )
            persisted = False
            if subject_id and self._store is not None:
                replace_with_samples = getattr(self._store, "replace_with_samples", None)
                if callable(replace_with_samples):
                    samples = [self._prepare_sample(item) for item in accepted_images]
                    replace_with_samples(template, samples)
                else:
                    # Preserve compatibility with non-SQLite TemplateStore backends.
                    self._store.upsert(template)
                persisted = True
            enrolled = EnrolledTemplate(
                subject_id=subject_id,
                model_name=template.model_name,
                embedding_dim=template.embedding_dim,
                vector_count=len(template.vectors),
                angles=[v.angle for v in template.vectors],
                persisted=persisted,
            )

        return ImageEnrollmentResult(
            request_id=request_id,
            subject_id=subject_id,
            passed=passed,
            summary=self._summary(passed, accepted, len(images)),
            images=outcomes,
            accepted_count=accepted,
            errors=errors,
            enrolled_template=enrolled,
        )

    def _evaluate_image(
        self, pipeline: ValidationPipeline, index: int, filename: str, image: np.ndarray
    ) -> tuple[ImageOutcome, _AcceptedImage | None]:
        if image is None or image.size == 0:
            return ImageOutcome(filename, False, "UNREADABLE", "", 0.0), None

        # Each photo is independent: clear motion/pose history so image N is not
        # judged against image N-1's landmarks.
        pipeline.reset()
        frame = Frame(image=image, index=index, timestamp=float(index))
        result = pipeline.process(frame)

        if result.primary is None:
            return ImageOutcome(filename, False, "NO_FACE", "", 0.0), None
        if len(result.faces) > 1:
            return ImageOutcome(filename, False, "MULTIPLE_FACES", "", 0.0), None
        if not result.accepted:
            gate = result.report.failed_gate_names()[0] if result.report else "unknown"
            return ImageOutcome(filename, False, f"LOW_QUALITY:{gate}", "", result.score), None

        angle = _bucket_to_angle(result.bucket) if result.bucket else "front"
        build_input = TemplateBuildInput(
            image=image,
            landmarks=result.primary.landmarks,
            angle=angle,
            quality_score=float(result.score),
            timestamp_ms=index,
            image_id=filename,
        )
        accepted_image = _AcceptedImage(build_input=build_input, bbox=result.primary.bbox)
        return ImageOutcome(
            filename, True, "", angle, round(float(result.score), 5)
        ), accepted_image

    @staticmethod
    def _prepare_sample(accepted: _AcceptedImage) -> FaceSampleWrite:
        build_input = accepted.build_input
        aligned = align_face(build_input.image, build_input.landmarks)
        crop = ImageEnrollmentService._face_crop(
            build_input.image, accepted.bbox, fallback=aligned
        )
        return FaceSampleWrite(
            crop_jpeg=ImageEnrollmentService._encode_jpeg(crop),
            aligned_jpeg=ImageEnrollmentService._encode_jpeg(aligned),
            pose=build_input.angle,
            quality_score=float(build_input.quality_score),
            source_filename=build_input.image_id,
            captured_at_ms=int(build_input.timestamp_ms),
        )

    @staticmethod
    def _face_crop(image: np.ndarray, bbox: BBox, *, fallback: np.ndarray) -> np.ndarray:
        clipped = bbox.clipped_to(int(image.shape[1]), int(image.shape[0]))
        x1, y1, x2, y2 = clipped.as_int_tuple()
        crop = image[y1:y2, x1:x2]
        if crop.size:
            return crop

        # A detector should never accept an out-of-frame box. Keeping the
        # aligned face as the retained crop is still privacy-conscious and lets
        # custom/test pipelines persist a coherent gallery.
        return fallback.copy()

    @staticmethod
    def _encode_jpeg(image: np.ndarray) -> bytes:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("failed to encode retained face sample as JPEG")
        return encoded.tobytes()

    @staticmethod
    def _summary(passed: bool, accepted: int, total: int) -> str:
        if passed:
            return f"Enrolled from {accepted}/{total} usable image(s)."
        return f"Only {accepted}/{total} image(s) were usable; enrollment not created."
