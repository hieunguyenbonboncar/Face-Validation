"""FastAPI entry point: enroll a student's face from a video or from photos."""

from __future__ import annotations

import os
import tempfile
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from face_validation.attendance import open_attendance
from face_validation.config import load_config
from face_validation.embed.onnx_embedder import build_embedder
from face_validation.image_enrollment import ImageEnrollmentService
from face_validation.local_camera_recognition import LocalCameraRecognitionService
from face_validation.passenger_flow import PassengerFlowDemoStore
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
_recognize_lock = threading.RLock()
_local_camera_service_lock = threading.Lock()
_local_camera_service: LocalCameraRecognitionService | None = None
MAX_IMAGE_PIXELS = 50_000_000  # ~50 MP: generous for phone photos, blocks decompression bombs
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    close_local_camera_service()
    # On shutdown, close the cached SQLite connection if it was ever opened.
    # `currsize` avoids building the components (and loading the model) just to
    # tear them down when nothing ever used them. `getattr` keeps this robust
    # when a test has swapped `_components` for a plain function.
    template_store_info = getattr(get_template_store, "cache_info", None)
    if template_store_info is not None and template_store_info().currsize:
        get_template_store().close()
    roster_info = getattr(get_roster, "cache_info", None)
    if roster_info is not None and roster_info().currsize:
        get_roster().close()
    attendance_info = getattr(get_attendance, "cache_info", None)
    if attendance_info is not None and attendance_info().currsize:
        get_attendance().close()
    for fn in (
        _components,
        get_config,
        get_roster,
        get_attendance,
        get_template_store,
        get_passenger_flow,
        get_recognition_engine,
        get_local_camera_service,
        get_validation_service,
        get_image_enrollment_service,
    ):
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()


app = FastAPI(title="Face Validation API", version="0.1.0", lifespan=lifespan)


@lru_cache(maxsize=1)
def get_config():
    config_path = os.getenv("FACE_VALIDATION_CONFIG")
    return load_config(config_path) if config_path else load_config()


@lru_cache(maxsize=1)
def get_template_store():
    """Template access for recognition and CMS reads, independent of the model."""
    return open_store(get_config())


@lru_cache(maxsize=1)
def _components():
    """Load config + build the embedder and store once, shared by both services.

    One embedder (an ONNX model) and one store (a single SQLite connection with
    its own lock) are reused across every request and both endpoints.
    """
    cfg = get_config()
    return cfg, build_embedder(cfg), get_template_store()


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
    return open_roster(get_config())


@lru_cache(maxsize=1)
def get_attendance():
    """The per-trip attendance store, built once and shared across requests."""
    return open_attendance(get_config())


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


@lru_cache(maxsize=1)
def get_passenger_flow() -> PassengerFlowDemoStore:
    return PassengerFlowDemoStore(seed_demo_data=False)


def get_local_camera_service() -> LocalCameraRecognitionService:
    global _local_camera_service
    from face_validation.capture.webcam import WebcamSource

    with _local_camera_service_lock:
        if _local_camera_service is None:
            _local_camera_service = LocalCameraRecognitionService(
                lambda: WebcamSource(get_config().capture),
                get_recognition_engine(),
                _passenger_face_results,
                engine_lock=_recognize_lock,
            )
        return _local_camera_service


def close_local_camera_service() -> None:
    global _local_camera_service
    with _local_camera_service_lock:
        service = _local_camera_service
        _local_camera_service = None
    if service is not None:
        service.close()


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


# ───────────────────────────── passenger flow demo ─────────────────────────────


class PassengerIn(BaseModel):
    business_id: str | None = None
    full_name: str
    phone: str = ""
    notes: str = ""
    vehicle_id: str | None = None
    contacts: list[dict] = Field(default_factory=list)


class PassengerPatchIn(BaseModel):
    full_name: str | None = None
    phone: str | None = None
    notes: str | None = None
    status: str | None = None
    contacts: list[dict] = Field(default_factory=list)


class VehicleAssignmentIn(BaseModel):
    vehicle_id: str


class ContactIn(BaseModel):
    full_name: str
    phone: str
    relationship: str = "guardian"
    enable_notification: bool = True
    enable_messaging: bool = True


class DevicePassengerEventIn(BaseModel):
    passenger_id: str | None = None
    full_name: str | None = None
    phone: str = ""
    lat: float | None = None
    lng: float | None = None
    raw_payload: dict = Field(default_factory=dict)


class TripStartIn(BaseModel):
    business_id: str | None = None
    businessId: str | None = None
    vehicle_id: str | None = None
    vehicleId: str | None = None
    driver_name: str | None = None
    driverName: str | None = None
    name: str = "Chuyen moi"


class FaceTemplateLinkIn(BaseModel):
    passenger_id: str


class LocalCameraStartIn(BaseModel):
    mode: str = "checkin"


def _payload(model: BaseModel) -> dict:
    dump = getattr(model, "model_dump", None)
    if dump is not None:
        return dump(exclude_none=True)
    return model.dict(exclude_none=True)


def _safe_enrolled_ids() -> set[str]:
    try:
        return _enrolled_ids()
    except Exception:
        return set()


def _sample_value(sample: dict, snake: str, camel: str, default=None):
    return sample.get(snake, sample.get(camel, default))


def _api_timestamp(value) -> str:
    text = str(value or "")
    if len(text) == 19 and text[10] == " ":
        return text.replace(" ", "T") + "Z"
    return text


def _face_template_dict(
    template, updated_at: str, passenger: dict | None, samples: list[dict]
) -> dict:
    qualities = [float(vector.quality_score) for vector in template.vectors]
    angles = list(dict.fromkeys(vector.angle for vector in template.vectors))
    sample_rows = [
        {
            "sampleId": _sample_value(sample, "sample_id", "sampleId"),
            "angle": sample.get("angle", sample.get("pose", "front")),
            "qualityScore": float(
                _sample_value(sample, "quality_score", "qualityScore", 0.0)
            ),
            "originalFilename": sample.get(
                "original_filename",
                sample.get(
                    "originalFilename",
                    sample.get("source_filename", sample.get("sourceFilename", "")),
                ),
            ),
            "source": _sample_value(sample, "source", "source", "face_validation"),
            "capturedAt": _api_timestamp(
                sample.get(
                    "captured_at",
                    sample.get(
                        "capturedAt", sample.get("created_at", sample.get("createdAt", ""))
                    ),
                )
            ),
        }
        for sample in samples
    ]
    for sample in sample_rows:
        sample_id = sample["sampleId"]
        sample["cropUrl"] = f"/api/v1/face-samples/{sample_id}/crop"
        sample["alignedUrl"] = f"/api/v1/face-samples/{sample_id}/aligned"
    return {
        "subjectId": template.subject_id,
        "passenger": passenger,
        "linked": passenger is not None,
        "modelName": template.model_name,
        "embeddingDim": template.embedding_dim,
        "vectorCount": len(template.vectors),
        "angles": angles,
        "qualityAverage": round(sum(qualities) / len(qualities), 5),
        "qualityMin": round(min(qualities), 5),
        "qualityMax": round(max(qualities), 5),
        "updatedAt": _api_timestamp(updated_at),
        "sampleCount": len(sample_rows),
        "previewUrl": sample_rows[0]["cropUrl"] if sample_rows else None,
        "samples": sample_rows,
    }


def _face_media_for_passenger(passenger_id: str) -> list[dict]:
    store = get_template_store()
    template = store.get(passenger_id)
    if template is None:
        return []
    sample_loader = getattr(store, "face_samples", None)
    samples = sample_loader(passenger_id) if sample_loader is not None else []
    media = []
    for sample in samples:
        sample_id = _sample_value(sample, "sample_id", "sampleId")
        media.append(
            {
                "mediaId": sample_id,
                "type": "face_validation_sample",
                "sampleId": sample_id,
                "subjectId": passenger_id,
                "angle": sample.get("angle", sample.get("pose", "front")),
                "qualityScore": float(
                    _sample_value(sample, "quality_score", "qualityScore", 0.0)
                ),
                "cropUrl": f"/api/v1/face-samples/{sample_id}/crop",
                "alignedUrl": f"/api/v1/face-samples/{sample_id}/aligned",
                "capturedAt": _api_timestamp(
                    sample.get(
                        "captured_at",
                        sample.get(
                            "capturedAt",
                            sample.get("created_at", sample.get("createdAt", "")),
                        ),
                    )
                ),
            }
        )
    if media:
        return media
    return [
        {
            "mediaId": f"{passenger_id}:template",
            "type": "face_template",
            "subjectId": passenger_id,
            "vectorCount": len(template.vectors),
            "modelName": template.model_name,
        }
    ]


@app.get("/api/v1/passenger-flow/demo")
def passenger_flow_demo() -> dict:
    return get_passenger_flow().snapshot()


@app.post("/api/v1/passenger-flow/reset")
def reset_passenger_flow_demo() -> dict:
    return get_passenger_flow().reset()


@app.get("/api/v1/passenger-flow/day-board")
def passenger_day_board(day: str | None = None) -> dict:
    return get_passenger_flow().day_board(day, enrolled_ids=_safe_enrolled_ids())


@app.get("/api/v1/notifications")
def list_notifications(type: str | None = None) -> dict:  # noqa: A002 - API query name
    notifications = get_passenger_flow().snapshot()["notifications"]
    if type:
        notifications = [n for n in notifications if n["type"] == type]
    return {"notifications": notifications, "total": len(notifications)}


@app.get("/api/v1/passengers")
def list_passengers(
    business_id: str | None = None,
    vehicle_id: str | None = None,
    trip_id: str | None = None,
) -> dict:
    return get_passenger_flow().list_passengers(
        business_id=business_id,
        vehicle_id=vehicle_id,
        trip_id=trip_id,
        enrolled_ids=_safe_enrolled_ids(),
    )


@app.post("/api/v1/passengers", status_code=201)
def create_passenger(payload: PassengerIn) -> dict:
    try:
        return get_passenger_flow().create_passenger(_payload(payload))
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail={"code": "INVALID_PASSENGER", "message": str(exc)}
        ) from exc


@app.get("/api/v1/passengers/{passenger_id}")
def get_passenger(passenger_id: str) -> dict:
    passenger = get_passenger_flow().get_passenger(passenger_id)
    if passenger is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    passenger["media"] = _face_media_for_passenger(passenger_id)
    return passenger


@app.patch("/api/v1/passengers/{passenger_id}")
def update_passenger(passenger_id: str, payload: PassengerPatchIn) -> dict:
    try:
        passenger = get_passenger_flow().update_passenger(passenger_id, _payload(payload))
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail={"code": "INVALID_PASSENGER", "message": str(exc)}
        ) from exc
    if passenger is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return passenger


@app.post("/api/v1/passengers/{passenger_id}/assign-vehicle")
def assign_passenger_vehicle(passenger_id: str, payload: VehicleAssignmentIn) -> dict:
    passenger = get_passenger_flow().assign_vehicle(passenger_id, payload.vehicle_id)
    if passenger is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return passenger


@app.post("/api/v1/passengers/{passenger_id}/unassign-vehicle")
def unassign_passenger_vehicle(passenger_id: str) -> dict:
    passenger = get_passenger_flow().assign_vehicle(passenger_id, None)
    if passenger is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return passenger


@app.get("/api/v1/passengers/{passenger_id}/contacts")
def list_passenger_contacts(passenger_id: str) -> dict:
    contacts = get_passenger_flow().contacts_for(passenger_id)
    if contacts is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return {"contacts": contacts, "total": len(contacts)}


@app.post("/api/v1/passengers/{passenger_id}/contacts", status_code=201)
def add_passenger_contact(passenger_id: str, payload: ContactIn) -> dict:
    if get_passenger_flow().get_passenger(passenger_id) is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return get_passenger_flow().add_contact(passenger_id, _payload(payload))


@app.get("/api/v1/passengers/{passenger_id}/events")
def list_passenger_events(passenger_id: str) -> dict:
    events = get_passenger_flow().events_for(passenger_id)
    if events is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return {"events": events, "total": len(events)}


@app.get("/api/v1/passengers/{passenger_id}/alarms")
def list_passenger_alarms(passenger_id: str) -> dict:
    alarms = get_passenger_flow().alarms_for(passenger_id)
    if alarms is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such passenger."}
        )
    return {"alarms": alarms, "total": len(alarms)}


@app.get("/api/v1/trips")
def list_trips(business_id: str | None = None, status: str | None = None) -> dict:
    return get_passenger_flow().list_trips(business_id=business_id, status=status)


@app.get("/api/v1/trips/business/{business_id}")
def list_business_trips(business_id: str, status: str | None = None) -> dict:
    return get_passenger_flow().list_trips(business_id=business_id, status=status)


@app.get("/api/v1/trips/{trip_id}")
def get_trip(trip_id: str) -> dict:
    trip = get_passenger_flow().get_trip(trip_id)
    if trip is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such trip."}
        )
    return trip


@app.post("/api/v1/trips/check-in")
def start_trip(payload: TripStartIn) -> dict:
    try:
        return get_passenger_flow().start_trip(_payload(payload))
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "NOT_FOUND", "message": f"No such {str(exc).strip(chr(39))}."},
        ) from exc


@app.post("/api/v1/trips/{trip_id}/checkout")
def checkout_trip(trip_id: str) -> dict:
    result = get_passenger_flow().checkout_trip(trip_id)
    if result is None:
        raise HTTPException(
            status_code=404, detail={"code": "NOT_FOUND", "message": "No such trip."}
        )
    return result


@app.post("/api/v1/devices/{device_name}/passengers/check-in")
def device_passenger_check_in(device_name: str, payload: DevicePassengerEventIn) -> dict:
    try:
        return get_passenger_flow().device_check_in(device_name, _payload(payload))
    except KeyError as exc:
        status = 404 if str(exc).strip("'") in {"device", "passenger"} else 400
        raise HTTPException(
            status_code=status,
            detail={"code": "NOT_FOUND", "message": f"No such {str(exc).strip(chr(39))}."},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "NO_ACTIVE_TRIP", "message": str(exc)},
        ) from exc


@app.post("/api/v1/devices/{device_name}/passengers/check-out")
def device_passenger_check_out(device_name: str, payload: DevicePassengerEventIn) -> dict:
    try:
        return get_passenger_flow().device_check_out(device_name, _payload(payload))
    except KeyError as exc:
        status = 404 if str(exc).strip("'") in {"device", "passenger"} else 400
        raise HTTPException(
            status_code=status,
            detail={"code": "NOT_FOUND", "message": f"No such {str(exc).strip(chr(39))}."},
        ) from exc
    except ValueError as exc:
        code = "PASSENGER_REQUIRED" if "passenger_id" in str(exc) else "NO_ACTIVE_TRIP"
        status = 422 if code == "PASSENGER_REQUIRED" else 409
        raise HTTPException(
            status_code=status,
            detail={"code": code, "message": str(exc)},
        ) from exc


def _face_template_rows() -> list[dict]:
    store = get_template_store()
    metadata_loader = getattr(store, "all_with_metadata", None)
    records = metadata_loader() if metadata_loader is not None else [
        (template, "") for template in store.all()
    ]
    sample_loader = getattr(store, "face_samples", None)
    flow = get_passenger_flow()
    rows = []
    for template, updated_at in records:
        samples = sample_loader(template.subject_id) if sample_loader is not None else []
        rows.append(
            _face_template_dict(
                template,
                updated_at,
                flow.get_passenger(template.subject_id),
                samples,
            )
        )
    return rows


@app.get("/api/v1/face-templates")
def list_face_templates() -> dict:
    rows = _face_template_rows()
    return {
        "templates": rows,
        "total": len(rows),
        "vectorCount": sum(row["vectorCount"] for row in rows),
        "sampleCount": sum(row["sampleCount"] for row in rows),
        "linkedCount": sum(1 for row in rows if row["linked"]),
        "orphanCount": sum(1 for row in rows if not row["linked"]),
    }


@app.get("/api/v1/face-templates/{subject_id}")
def get_face_template(subject_id: str) -> dict:
    row = next(
        (template for template in _face_template_rows() if template["subjectId"] == subject_id),
        None,
    )
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "NOT_FOUND", "message": "No such face template."},
        )
    return row


@app.post("/api/v1/face-templates/{subject_id}/link")
def link_face_template(subject_id: str, payload: FaceTemplateLinkIn) -> dict:
    passenger_id = payload.passenger_id.strip()
    passenger = get_passenger_flow().get_passenger(passenger_id)
    if passenger is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "PASSENGER_NOT_FOUND", "message": "No such passenger."},
        )
    store = get_template_store()
    if store.get(subject_id) is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "TEMPLATE_NOT_FOUND", "message": "No such face template."},
        )
    if subject_id == passenger_id:
        return get_face_template(subject_id)
    if subject_id != passenger_id and store.get(passenger_id) is not None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "TARGET_ALREADY_ENROLLED",
                "message": "The target passenger already has a face template.",
            },
        )
    reassign = getattr(store, "reassign_subject", None)
    if reassign is None:
        raise HTTPException(
            status_code=501,
            detail={"code": "NOT_SUPPORTED", "message": "This store cannot relink templates."},
        )
    try:
        reassign(subject_id, passenger_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "TARGET_ALREADY_ENROLLED", "message": str(exc)},
        ) from exc
    return get_face_template(passenger_id)


@app.get("/api/v1/face-samples/{sample_id}/{variant}")
def get_face_sample_image(sample_id: str, variant: str):
    if variant not in {"crop", "aligned"}:
        raise HTTPException(
            status_code=422,
            detail={"code": "BAD_VARIANT", "message": "variant must be crop or aligned."},
        )
    store = get_template_store()
    image_reader = getattr(store, "read_face_sample_image", None)
    data = image_reader(sample_id, variant) if image_reader is not None else None
    if data is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "NOT_FOUND", "message": "No such face sample image."},
        )
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.post("/api/v1/passenger-flow/recognize/start")
def start_passenger_recognition_session() -> dict:
    with _recognize_lock:
        count = _start_scan_session()
    return {"ready": True, "templateCount": count}


def _passenger_face_results(tracked_faces, mode: str, width: int, height: int) -> list[dict]:
    flow = get_passenger_flow()
    faces: list[dict] = []
    for tracked in tracked_faces:
        subject_id = tracked.subject_id
        box = _normalized_box(tracked.bbox, width, height)
        if subject_id is None:
            faces.append(
                {
                    "trackId": tracked.track_id,
                    "recognized": False,
                    "subjectId": None,
                    "name": "Nguoi la" if tracked.attempted else "",
                    "score": round(float(tracked.score), 3),
                    "bbox": box,
                    "status": "unknown",
                    "justMarked": False,
                }
            )
            continue

        passenger = flow.get_passenger(subject_id)
        if passenger is None:
            faces.append(
                {
                    "trackId": tracked.track_id,
                    "recognized": True,
                    "subjectId": subject_id,
                    "name": subject_id,
                    "score": round(float(tracked.score), 3),
                    "bbox": box,
                    "status": "not_passenger",
                    "justMarked": False,
                }
            )
            continue

        result = (
            flow.device_check_in(
                "dashcam-51f", {"passenger_id": subject_id, "disable_toggle": True}
            )
            if mode == "checkin"
            else flow.device_check_out(
                "dashcam-51f", {"passenger_id": subject_id, "disable_toggle": True}
            )
        )
        marked = not (result.get("alreadyOpen") or result.get("alreadyClosed"))
        faces.append(
            {
                "trackId": tracked.track_id,
                "recognized": True,
                "subjectId": subject_id,
                "name": passenger["fullName"],
                "score": round(float(tracked.score), 3),
                "bbox": box,
                "status": result["event"]["eventType"] if result["event"] else "unchanged",
                "justMarked": marked,
                "event": result["event"],
            }
        )
    return faces


def _require_loopback(request: Request) -> None:
    host = request.client.host if request.client is not None else ""
    if host == "testclient":
        return
    try:
        loopback = ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "LOCAL_CAMERA_LOOPBACK_ONLY",
                "message": "Local camera routes are available only from this machine.",
            },
        )


@app.post("/api/v1/passenger-flow/local-camera/start")
def start_local_passenger_camera(payload: LocalCameraStartIn, request: Request) -> dict:
    _require_loopback(request)
    if payload.mode not in ("checkin", "checkout"):
        raise HTTPException(
            status_code=422,
            detail={"code": "BAD_MODE", "message": "mode must be 'checkin' or 'checkout'."},
        )

    service = get_local_camera_service()
    with _recognize_lock:
        current = service.status()
        if current["running"]:
            if current["mode"] != payload.mode:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "CAMERA_MODE_CONFLICT",
                        "message": f"Camera is already running in {current['mode']} mode.",
                    },
                )
            service.heartbeat()
            return {
                **current,
                "ready": True,
                "templateCount": len(_enrolled_ids()),
            }
        template_count = _start_scan_session()
        try:
            status = service.start(payload.mode)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "CAMERA_STATE_CONFLICT", "message": str(exc)},
            ) from exc
    if not status["running"]:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "LOCAL_CAMERA_UNAVAILABLE",
                "message": status["error"] or "Local camera did not start.",
            },
        )
    return {**status, "ready": True, "templateCount": template_count}


@app.post("/api/v1/passenger-flow/local-camera/stop")
def stop_local_passenger_camera(request: Request) -> dict:
    _require_loopback(request)
    return get_local_camera_service().stop()


@app.get("/api/v1/passenger-flow/local-camera/status")
def local_passenger_camera_status(request: Request) -> dict:
    _require_loopback(request)
    service = get_local_camera_service()
    service.heartbeat()
    return service.status()


@app.get("/api/v1/passenger-flow/local-camera/stream")
def stream_local_passenger_camera(request: Request):
    _require_loopback(request)
    service = get_local_camera_service()
    if not service.status()["running"]:
        raise HTTPException(
            status_code=409,
            detail={"code": "CAMERA_NOT_RUNNING", "message": "Local camera is not running."},
        )
    return StreamingResponse(
        service.mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/api/v1/passenger-flow/recognize")
async def recognize_passenger_frame(
    frame: Annotated[UploadFile, File()],
    mode: Annotated[str, Form()] = "checkin",
) -> dict:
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
    engine = get_recognition_engine()
    event_route = "check-in" if mode == "checkin" else "check-out"

    with _recognize_lock:
        faces = _passenger_face_results(engine.process(image), mode, width, height)

    return {
        "faces": faces,
        "frame": {"width": width, "height": height},
        "mode": mode,
        "eventRoute": event_route,
    }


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
