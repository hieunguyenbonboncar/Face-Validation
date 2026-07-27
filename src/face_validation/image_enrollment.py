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

import numpy as np

from face_validation.config import AppConfig
from face_validation.embed.template import TemplateBuildInput, build_multi_vector_template
from face_validation.pipeline import ValidationPipeline
from face_validation.types import Frame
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

        for i, (filename, image) in enumerate(images):
            outcome, build_input = self._evaluate_image(pipeline, i, filename, image)
            outcomes.append(outcome)
            if build_input is not None:
                build_inputs.append(build_input)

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
    ) -> tuple[ImageOutcome, TemplateBuildInput | None]:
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
        return ImageOutcome(filename, True, "", angle, round(float(result.score), 5)), build_input

    @staticmethod
    def _summary(passed: bool, accepted: int, total: int) -> str:
        if passed:
            return f"Enrolled from {accepted}/{total} usable image(s)."
        return f"Only {accepted}/{total} image(s) were usable; enrollment not created."
