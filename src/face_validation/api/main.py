"""FastAPI entry point for mobile video upload validation."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from face_validation.config import load_config
from face_validation.video_validation import FaceVideoValidationService, VideoValidationSettings

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

app = FastAPI(title="Face Validation API", version="0.1.0")


@lru_cache(maxsize=1)
def get_validation_service() -> FaceVideoValidationService:
    config_path = os.getenv("FACE_VALIDATION_CONFIG")
    cfg = load_config(config_path) if config_path else load_config()
    pose_capture = cfg.video_validation.pose_capture
    settings = VideoValidationSettings(
        side_min_abs_yaw_deg=pose_capture.side_min_abs_yaw_deg,
        side_min_nose_offset_ratio=pose_capture.side_min_nose_offset_ratio,
        vertical_min_abs_pitch_deg=pose_capture.vertical_min_abs_pitch_deg,
    )
    return FaceVideoValidationService(cfg, settings)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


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

        result = get_validation_service().validate_file(path, request_id=request_id).to_dict()
        result["studentId"] = student_id
        result["capturePurpose"] = capture_purpose
        return result
