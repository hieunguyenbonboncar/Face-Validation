"""FastAPI entry point: enroll a student's face from a video or from photos."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from face_validation.config import load_config
from face_validation.embed.onnx_embedder import build_embedder
from face_validation.image_enrollment import ImageEnrollmentService
from face_validation.store import open_store
from face_validation.video_validation import FaceVideoValidationService, VideoValidationSettings

_ENROLL_PAGE = Path(__file__).parent / "static" / "enroll.html"

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_COUNT = 15
MAX_IMAGE_PIXELS = 50_000_000  # ~50 MP: generous for phone photos, blocks decompression bombs
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    # On shutdown, close the cached SQLite connection if it was ever opened.
    # `currsize` avoids building the components (and loading the model) just to
    # tear them down when nothing ever used them. `getattr` keeps this robust
    # when a test has swapped `_components` for a plain function.
    cache_info = getattr(_components, "cache_info", None)
    if cache_info is not None and cache_info().currsize:
        _, _, store = _components()
        store.close()
    for fn in (_components, get_validation_service, get_image_enrollment_service):
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()


app = FastAPI(title="Face Validation API", version="0.1.0", lifespan=lifespan)


@lru_cache(maxsize=1)
def _components():
    """Load config + build the embedder and store once, shared by both services.

    One embedder (an ONNX model) and one store (a single SQLite connection with
    its own lock) are reused across every request and both endpoints.
    """
    config_path = os.getenv("FACE_VALIDATION_CONFIG")
    cfg = load_config(config_path) if config_path else load_config()
    return cfg, build_embedder(cfg), open_store(cfg)


@lru_cache(maxsize=1)
def get_validation_service() -> FaceVideoValidationService:
    cfg, embedder, store = _components()
    pose_capture = cfg.video_validation.pose_capture
    settings = VideoValidationSettings(
        side_min_abs_yaw_deg=pose_capture.side_min_abs_yaw_deg,
        side_min_nose_offset_ratio=pose_capture.side_min_nose_offset_ratio,
        vertical_min_abs_pitch_deg=pose_capture.vertical_min_abs_pitch_deg,
    )
    return FaceVideoValidationService(cfg, settings, embedder=embedder, store=store)


@lru_cache(maxsize=1)
def get_image_enrollment_service() -> ImageEnrollmentService:
    cfg, embedder, store = _components()
    return ImageEnrollmentService(cfg, embedder=embedder, store=store)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/enroll", response_class=HTMLResponse)
def enroll_page() -> str:
    """A simple file-picker page for image enrollment, so a human can select
    photos and submit without crafting curl commands."""
    return _ENROLL_PAGE.read_text(encoding="utf-8")


@app.post("/api/v1/face-video/validate")
async def validate_face_video(
    video: Annotated[UploadFile, File()],
    student_id: Annotated[str | None, Form()] = None,
    capture_purpose: Annotated[str, Form()] = "bus_attendance",
) -> dict:
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail={
                "code": "UNSUPPORTED_FORMAT",
                "message": f"Unsupported video extension: {suffix or '<none>'}.",
            },
        )

    request_id = f"fv_{uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(prefix="face_validation_") as tmp:
        path = Path(tmp) / f"upload{suffix}"
        size = 0
        with path.open("wb") as fh:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "code": "VIDEO_TOO_LARGE",
                            "message": f"Video must be <= {MAX_UPLOAD_BYTES} bytes.",
                        },
                    )
                fh.write(chunk)

        result = (
            get_validation_service()
            .validate_file(path, request_id=request_id, subject_id=student_id)
            .to_dict()
        )
        result["studentId"] = student_id
        result["capturePurpose"] = capture_purpose
        return result


@app.post("/api/v1/face-image/enroll")
async def enroll_face_images(
    images: Annotated[list[UploadFile], File()],
    student_id: Annotated[str, Form()],
) -> dict:
    """Build a student's face template from one or more photos.

    `student_id` is required — image enrollment always targets a known student.
    Each image is decoded and passed to the enrollment service, which reports a
    per-image outcome and persists the template only if enough images qualify.
    """
    subject_id = student_id.strip()
    if not subject_id:
        raise HTTPException(
            status_code=422,
            detail={"code": "MISSING_STUDENT_ID", "message": "student_id must not be blank."},
        )
    if not images:
        raise HTTPException(
            status_code=422,
            detail={"code": "NO_IMAGES", "message": "At least one image is required."},
        )
    # Reject an oversized batch BEFORE reading any file, so a flood of uploads
    # cannot force the server to buffer them all first.
    if len(images) > MAX_IMAGE_COUNT:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "TOO_MANY_IMAGES",
                "message": f"At most {MAX_IMAGE_COUNT} images per request.",
            },
        )

    decoded: list[tuple[str, np.ndarray | None]] = []
    for upload in images:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail={
                    "code": "UNSUPPORTED_FORMAT",
                    "message": f"Unsupported image extension: {suffix or '<none>'}.",
                },
            )
        data = await _read_capped(upload, MAX_IMAGE_BYTES)
        # Decode here so a corrupt file becomes a per-image UNREADABLE outcome
        # rather than failing the whole batch. imdecode returns None on garbage.
        arr = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
        # Guard against a decompression bomb: a tiny compressed file can decode
        # into an enormous array. Cap total pixels regardless of byte size.
        if image is not None and image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "IMAGE_TOO_LARGE",
                    "message": f"Image exceeds {MAX_IMAGE_PIXELS} pixels.",
                },
            )
        decoded.append((upload.filename or "image", image))

    request_id = f"fv_{uuid4().hex[:12]}"
    return (
        get_image_enrollment_service()
        .enroll(decoded, subject_id=subject_id, request_id=request_id)
        .to_dict()
    )


async def _read_capped(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks, aborting with 413 once it exceeds max_bytes,
    so a huge file is never fully buffered before rejection."""
    buf = bytearray()
    while chunk := await upload.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "IMAGE_TOO_LARGE",
                    "message": f"Each image must be <= {max_bytes} bytes.",
                },
            )
    return bytes(buf)
