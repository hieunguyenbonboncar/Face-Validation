"""FastAPI entry point: enroll a student's face from a video or from photos."""

from __future__ import annotations

import os
import tempfile
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from face_validation.attendance import open_attendance
from face_validation.config import load_config
from face_validation.embed.onnx_embedder import build_embedder
from face_validation.image_enrollment import ImageEnrollmentService
from face_validation.roster import Student, open_roster
from face_validation.store import open_store
from face_validation.video_validation import FaceVideoValidationService, VideoValidationSettings

_STATIC_DIR = Path(__file__).parent / "static"
_ENROLL_PAGE = _STATIC_DIR / "enroll.html"
_APP_PAGE = _STATIC_DIR / "app.html"

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_FRAME_BYTES = 8 * 1024 * 1024  # one live-recognition frame (JPEG from the browser)
MAX_IMAGE_COUNT = 15

# The recognition engine and tracker hold per-session state and are not
# thread-safe. FastAPI runs sync endpoints in a threadpool, so serialize the
# recognize path. In the demo one browser posts frames one at a time anyway.
_recognize_lock = threading.Lock()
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
    roster_info = getattr(get_roster, "cache_info", None)
    if roster_info is not None and roster_info().currsize:
        get_roster().close()
    attendance_info = getattr(get_attendance, "cache_info", None)
    if attendance_info is not None and attendance_info().currsize:
        get_attendance().close()
    for fn in (
        _components,
        get_roster,
        get_attendance,
        get_recognition_engine,
        get_validation_service,
        get_image_enrollment_service,
    ):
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


@lru_cache(maxsize=1)
def get_roster():
    """The student roster store, built once and shared across requests."""
    cfg, _, _ = _components()
    return open_roster(cfg)


@lru_cache(maxsize=1)
def get_attendance():
    """The per-trip attendance store, built once and shared across requests."""
    cfg, _, _ = _components()
    return open_attendance(cfg)


@lru_cache(maxsize=1)
def get_recognition_engine():
    """The live recognition engine (detector + recognizer + tracker), built once.

    Reuses the shared embedder and reads the enrolled templates from the shared
    store, so there is one model in memory, not a second copy. Tracking state
    lives here and persists across frames, which is the whole point — the tracker
    votes each identity over a window before the UI shows a name.
    """
    from face_validation.detect.scrfd import ScrfdDetector
    from face_validation.recognize.engine import RecognitionEngine
    from face_validation.recognize.recognizer import FaceRecognizer
    from face_validation.recognize.tracker import FaceTracker

    cfg, embedder, store = _components()
    detector = ScrfdDetector(cfg.detector, cfg.resolve_path(cfg.detector.model_path))
    recognizer = FaceRecognizer(
        cfg.recognize,
        detector,
        embedder,
        store.all(),
        match_min_similarity=cfg.embed.match_min_similarity,
        match_min_margin=cfg.embed.match_min_margin,
    )
    tracker = FaceTracker(cfg.recognize.tracker)
    return RecognitionEngine(recognizer, tracker, cfg.recognize.recognize_every_n)


def _enrolled_ids() -> set[str]:
    """Subject ids that currently have a face template. Loading every template
    is fine at one-bus scale; a larger deployment would add an id-only query."""
    _, _, store = _components()
    return {template.subject_id for template in store.all()}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/enroll", response_class=HTMLResponse)
def enroll_page() -> str:
    """A simple file-picker page for image enrollment, so a human can select
    photos and submit without crafting curl commands."""
    return _ENROLL_PAGE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def app_page() -> str:
    """The single-page attendance web app (students, check-in/out, reconcile)."""
    return _APP_PAGE.read_text(encoding="utf-8")


# ──────────────────────────── student roster ────────────────────────────


class StudentIn(BaseModel):
    """Create/update payload for a student. `student_id` is optional on create —
    the server generates one when blank so the UI can add a student before a code
    is assigned."""

    student_id: str | None = Field(default=None)
    full_name: str
    class_name: str = ""
    pickup_point: str = ""
    parent_name: str = ""
    parent_phone: str = ""


@app.get("/api/v1/students")
def list_students() -> dict:
    enrolled = _enrolled_ids()
    students = get_roster().all()
    return {
        "students": [s.to_dict(enrolled=s.student_id in enrolled) for s in students],
        "total": len(students),
        "enrolledCount": sum(1 for s in students if s.student_id in enrolled),
    }


@app.post("/api/v1/students", status_code=201)
def create_student(payload: StudentIn) -> dict:
    name = payload.full_name.strip()
    if not name:
        raise HTTPException(
            status_code=422,
            detail={"code": "MISSING_NAME", "message": "full_name must not be blank."},
        )
    student_id = (payload.student_id or "").strip() or f"student_{uuid4().hex[:8]}"
    try:
        stored = get_roster().upsert(
            Student(
                student_id=student_id,
                full_name=name,
                class_name=payload.class_name.strip(),
                pickup_point=payload.pickup_point.strip(),
                parent_name=payload.parent_name.strip(),
                parent_phone=payload.parent_phone.strip(),
            )
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail={"code": "INVALID_STUDENT", "message": str(exc)}
        ) from exc
    return stored.to_dict(enrolled=student_id in _enrolled_ids())


@app.get("/api/v1/students/{student_id}")
def get_student(student_id: str) -> dict:
    student = get_roster().get(student_id)
    if student is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such student."}
        )
    return student.to_dict(enrolled=student_id in _enrolled_ids())


@app.delete("/api/v1/students/{student_id}")
def delete_student(student_id: str) -> dict:
    removed = get_roster().delete(student_id)
    if not removed:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such student."}
        )
    # Also drop the biometric template so a deleted student leaves no trace.
    _, _, store = _components()
    template_removed = store.delete(student_id)
    return {"deleted": True, "templateDeleted": template_removed}


# ─────────────────── live recognition & attendance ───────────────────


def _start_scan_session() -> int:
    """Reload the latest enrolled templates and clear tracking state, so a scan
    starts fresh and recognizes anyone enrolled since the engine was built.
    Returns the number of templates now loaded."""
    _, _, store = _components()
    templates = store.all()
    engine = get_recognition_engine()
    engine.reload_templates(templates)
    engine.reset()
    return len(templates)


@app.post("/api/v1/recognize/start")
def start_recognition_session() -> dict:
    """Begin a scanning session (check-in or check-out) without clearing the
    attendance board — reloads templates and resets the tracker."""
    with _recognize_lock:
        count = _start_scan_session()
    return {"ready": True, "templateCount": count}


@app.post("/api/v1/attendance/reset")
def reset_attendance() -> dict:
    """Start a brand-new trip: clear the board and reset the scanner."""
    with _recognize_lock:
        get_attendance().reset()
        count = _start_scan_session()
    return {"reset": True, "templateCount": count}


@app.post("/api/v1/recognize")
async def recognize_frame(
    frame: Annotated[UploadFile, File()],
    mode: Annotated[str, Form()] = "checkin",
) -> dict:
    """Recognize every face in one camera frame and mark attendance.

    The browser posts JPEG frames from the laptop webcam. Each recognized (and
    tracker-confirmed) student is marked boarded (check-in) or alighted
    (check-out); the response carries per-face boxes and identities for overlay.
    """
    if mode not in ("checkin", "checkout"):
        raise HTTPException(
            status_code=422,
            detail={"code": "BAD_MODE", "message": "mode must be 'checkin' or 'checkout'."},
        )

    data = await _read_capped(frame, MAX_FRAME_BYTES)
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if image is None:
        raise HTTPException(
            status_code=400,
            detail={"code": "UNREADABLE_FRAME", "message": "Could not decode the frame."},
        )

    height, width = image.shape[:2]
    roster = {s.student_id: s for s in get_roster().all()}
    attendance = get_attendance()
    engine = get_recognition_engine()

    faces: list[dict] = []
    with _recognize_lock:
        for tracked in engine.process(image):
            box = _normalized_box(tracked.bbox, width, height)
            subject_id = tracked.subject_id
            if subject_id is None:
                # Present but not (yet) identified: a passer-by or an unconfirmed
                # track. Shown as an unknown box, never marked.
                faces.append(
                    {
                        "trackId": tracked.track_id,
                        "recognized": False,
                        "subjectId": None,
                        "name": "Người lạ" if tracked.attempted else "",
                        "className": "",
                        "score": round(float(tracked.score), 3),
                        "bbox": box,
                        "status": "unknown",
                        "justMarked": False,
                    }
                )
                continue

            student = roster.get(subject_id)
            if mode == "checkin":
                record, newly = attendance.mark_boarded(subject_id)
            else:
                record, newly = attendance.mark_alighted(subject_id)
            faces.append(
                {
                    "trackId": tracked.track_id,
                    "recognized": True,
                    "subjectId": subject_id,
                    "name": student.full_name if student else subject_id,
                    "className": student.class_name if student else "",
                    "score": round(float(tracked.score), 3),
                    "bbox": box,
                    "status": record.status(),
                    "justMarked": newly,
                }
            )

    return {"faces": faces, "frame": {"width": width, "height": height}, "mode": mode}


@app.get("/api/v1/attendance")
def attendance_board() -> dict:
    """The current trip's attendance, joined with the roster: every registered
    student plus their boarded/alighted status and times."""
    roster = get_roster().all()
    records = {r.student_id: r for r in get_attendance().all()}
    enrolled = _enrolled_ids()

    students: list[dict] = []
    for student in roster:
        record = records.get(student.student_id)
        entry = student.to_dict(enrolled=student.student_id in enrolled)
        entry["status"] = record.status() if record else "expected"
        entry["boardedAt"] = record.boarded_at if record else ""
        entry["alightedAt"] = record.alighted_at if record else ""
        students.append(entry)

    boarded = sum(1 for s in students if s["boardedAt"])
    alighted = sum(1 for s in students if s["alightedAt"])
    on_board = sum(1 for s in students if s["boardedAt"] and not s["alightedAt"])
    return {
        "students": students,
        "total": len(students),
        "boardedCount": boarded,
        "alightedCount": alighted,
        "onBoardCount": on_board,
        "notBoardedCount": len(students) - boarded,
    }


def _normalized_box(bbox, width: int, height: int) -> dict:
    """Box as fractions of the frame, so the browser can scale it to any display
    size without knowing the capture resolution."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    return {
        "x": round(bbox.x1 / w, 5),
        "y": round(bbox.y1 / h, 5),
        "w": round(bbox.width / w, 5),
        "h": round(bbox.height / h, 5),
    }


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
