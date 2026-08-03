"""Tests for the local passenger-management demo flow."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from face_validation.api import main as api_main  # noqa: E402
from face_validation.embed.template import FaceTemplate, FaceTemplateVector  # noqa: E402
from face_validation.passenger_flow import PassengerFlowDemoStore  # noqa: E402
from face_validation.store import SqliteTemplateStore  # noqa: E402
from face_validation.store.sqlite_store import FaceSampleWrite  # noqa: E402


@pytest.fixture
def store():
    return PassengerFlowDemoStore()


@pytest.fixture
def template_store():
    value = SqliteTemplateStore(":memory:")
    yield value
    value.close()


@pytest.fixture
def client(monkeypatch, store, template_store):
    monkeypatch.setattr(api_main, "get_passenger_flow", lambda: store)
    monkeypatch.setattr(api_main, "_components", lambda: (None, None, template_store))
    monkeypatch.setattr(api_main, "get_template_store", lambda: template_store)
    with TestClient(api_main.app) as c:
        yield c


def _template(subject_id: str, vectors: int = 1) -> FaceTemplate:
    return FaceTemplate(
        subject_id=subject_id,
        model_name="w600k_mbf",
        embedding_dim=4,
        vectors=[
            FaceTemplateVector(
                angle="front" if index == 0 else "left",
                embedding=np.asarray([1.0, index + 1.0, 0.0, 0.0], dtype=np.float32),
                quality_score=0.8 - index * 0.1,
                timestamp_ms=index,
                image_id=f"{subject_id}-{index}.jpg",
            )
            for index in range(vectors)
        ],
    )


class FakeLocalCameraService:
    def __init__(self, *, error: str | None = None):
        self.error = error
        self.mode = None
        self.running = False
        self.stop_count = 0
        self.heartbeat_count = 0

    def start(self, mode):
        self.mode = mode if self.error is None else None
        self.running = self.error is None
        return self.status()

    def stop(self):
        self.stop_count += 1
        self.running = False
        self.mode = None
        return self.status()

    def status(self):
        return {
            "running": self.running,
            "mode": self.mode,
            "error": self.error,
            "faces": [],
            "events": [],
            "frame": None,
            "fps": 0.0,
            "sequence": 0,
        }

    def heartbeat(self):
        self.heartbeat_count += 1

    def mjpeg_stream(self):
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\njpeg\r\n"


class TestPassengerFlowStore:
    def test_can_start_without_demo_passengers(self):
        empty_store = PassengerFlowDemoStore(seed_demo_data=False)

        assert empty_store.list_passengers()["total"] == 0
        assert empty_store.day_board()["rows"] == []

    def test_auto_create_check_in_assigns_vehicle_and_trip(self, store):
        result = store.device_check_in(
            "dashcam-51f", {"full_name": "Nguyen Van A", "phone": "0901234567"}
        )

        assert result["autoCreated"] is True
        assert result["passenger"]["vehicleId"] == "veh_51f"
        assert result["event"]["eventType"] == "check_in"
        assert result["event"]["tripId"] == "trip_morning"

    def test_second_check_in_toggles_to_check_out(self, store):
        first = store.device_check_in("dashcam-51f", {"passenger_id": "psg_chi"})
        second = store.device_check_in("dashcam-51f", {"passenger_id": "psg_chi"})

        assert first["event"]["eventType"] == "check_in"
        assert second["toggledToCheckout"] is True
        assert second["event"]["eventType"] == "check_out"

    def test_recognition_check_in_is_idempotent(self, store):
        first = store.device_check_in(
            "dashcam-51f", {"passenger_id": "psg_chi", "disable_toggle": True}
        )
        second = store.device_check_in(
            "dashcam-51f", {"passenger_id": "psg_chi", "disable_toggle": True}
        )

        assert first["event"]["eventType"] == "check_in"
        assert second["alreadyOpen"] is True
        assert second["event"]["eventType"] == "check_in"

    def test_trip_checkout_creates_missing_checkout_alarm_once(self, store):
        first = store.checkout_trip("trip_morning")
        second = store.checkout_trip("trip_morning")

        assert len(first["alarms"]) == 1
        assert first["alarms"][0]["passengerId"] == "psg_binh"
        assert len(second["alarms"]) == 0
        assert store.snapshot()["notifications"][0]["type"] == "passenger_missing_checkout"

    def test_checkout_requires_an_existing_passenger(self, store):
        with pytest.raises(ValueError, match="passenger_id"):
            store.device_check_out("dashcam-51f", {"full_name": "Should not exist"})

        assert store.list_passengers()["total"] == 3

    def test_scan_without_active_trip_creates_null_trip_event(self, store):
        store.checkout_trip("trip_morning")

        result = store.device_check_in("dashcam-51f", {"passenger_id": "psg_chi"})

        assert result["activeTrip"] is None
        assert result["event"]["eventType"] == "check_in"
        assert result["event"]["tripId"] is None

    def test_start_trip_creates_one_active_trip_per_vehicle(self, store):
        store.checkout_trip("trip_morning")

        first = store.start_trip(
            {"vehicle_id": "veh_51f", "driver_name": "Tai xe Moi", "name": "Chuyen moi"}
        )
        second = store.start_trip({"vehicle_id": "veh_51f"})

        assert first["alreadyActive"] is False
        assert first["trip"]["status"] == "active"
        assert first["trip"]["driverName"] == "Tai xe Moi"
        assert second["alreadyActive"] is True
        assert second["trip"]["tripId"] == first["trip"]["tripId"]

    def test_pre_trip_check_in_can_be_closed_after_trip_starts(self, store):
        store.checkout_trip("trip_morning")
        opened = store.device_check_in("dashcam-51f", {"passenger_id": "psg_chi"})
        store.start_trip({"vehicle_id": "veh_51f"})

        closed = store.device_check_out("dashcam-51f", {"passenger_id": "psg_chi"})

        assert opened["event"]["tripId"] is None
        assert closed["event"]["eventType"] == "check_out"
        assert closed["event"]["tripId"] is None

    def test_checkout_planned_trip_does_not_stop_vehicle_with_active_trip(self, store):
        result = store.checkout_trip("trip_afternoon")
        vehicle = next(v for v in store.snapshot()["vehicles"] if v["vehicleId"] == "veh_51f")

        assert result["trip"]["status"] == "completed"
        assert vehicle["status"] == "running"

    def test_day_board_uses_latest_event_for_repeated_trip_cycle(self, store):
        store.device_check_in("dashcam-51f", {"passenger_id": "psg_an"})

        row = next(
            row
            for row in store.day_board()["rows"]
            if row["passenger"]["passengerId"] == "psg_an"
        )
        assert row["status"] == "Still on bus"
        assert row["checkOutAt"] == ""

    def test_day_board_defaults_to_today_only(self, store):
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        store._seed_event("psg_chi", "check_in", "trip_yesterday", yesterday)

        board = store.day_board()

        assert all(row["date"] == board["day"] for row in board["rows"])

    def test_day_board_filters_by_local_trip_date(self, store):
        store.trips["trip_late_utc"] = {
            "tripId": "trip_late_utc",
            "businessId": "biz_sao_mai",
            "vehicleId": "veh_51f",
            "driverName": "Tai xe Dem",
            "startedAt": "2026-07-27T18:30:00+00:00",
            "endedAt": "",
            "status": "completed",
            "name": "Chuyen sat ngay",
        }
        store._seed_event(
            "psg_an",
            "check_in",
            "trip_late_utc",
            datetime(2026, 7, 27, 18, 45, tzinfo=timezone.utc),
        )

        board = store.day_board("2026-07-28")

        assert any(row["trip"]["tripId"] == "trip_late_utc" for row in board["rows"])


class TestPassengerFlowApi:
    def test_list_passengers_by_trip(self, client):
        response = client.get("/api/v1/passengers?business_id=biz_sao_mai&trip_id=trip_morning")

        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert {p["passengerId"] for p in body["passengers"]} == {"psg_an", "psg_binh"}

    def test_device_auto_create_endpoint(self, client):
        response = client.post(
            "/api/v1/devices/dashcam-51f/passengers/check-in",
            json={"full_name": "Auto Passenger", "phone": "0900000000"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["autoCreated"] is True
        assert body["passenger"]["externalCode"].startswith("PSG-")
        assert body["event"]["tripId"] == "trip_morning"

    def test_update_passenger_endpoint(self, client):
        response = client.patch(
            "/api/v1/passengers/psg_an",
            json={
                "full_name": "Nguyen Minh An Updated",
                "phone": "0909999000",
                "notes": "Changed pickup point",
                "contacts": [{"full_name": "Me An Moi", "phone": "0909999001"}],
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["fullName"] == "Nguyen Minh An Updated"
        assert body["phone"] == "0909999000"
        assert body["contacts"][0]["fullName"] == "Me An Moi"

    def test_checkout_trip_endpoint_creates_inbox_notification(self, client):
        response = client.post("/api/v1/trips/trip_morning/checkout")

        assert response.status_code == 200
        assert response.json()["alarms"][0]["alarmType"] == "missing_checkout"

        inbox = client.get("/api/v1/notifications?type=passenger_missing_checkout").json()
        assert inbox["total"] == 1
        assert inbox["notifications"][0]["data"]["passenger_id"] == "psg_binh"

    def test_start_trip_endpoint_after_checkout(self, client):
        client.post("/api/v1/trips/trip_morning/checkout")

        response = client.post(
            "/api/v1/trips/check-in",
            json={
                "business_id": "biz_sao_mai",
                "vehicle_id": "veh_51f",
                "driver_name": "Tai xe Moi",
                "name": "Chuyen moi",
            },
        )
        repeated = client.post("/api/v1/trips/check-in", json={"vehicle_id": "veh_51f"})

        assert response.status_code == 200
        assert response.json()["alreadyActive"] is False
        assert response.json()["trip"]["status"] == "active"
        assert repeated.json()["alreadyActive"] is True
        assert repeated.json()["trip"]["tripId"] == response.json()["trip"]["tripId"]

    def test_start_trip_endpoint_accepts_camel_case_payload(self, client):
        client.post("/api/v1/trips/trip_morning/checkout")

        response = client.post(
            "/api/v1/trips/check-in",
            json={
                "businessId": "biz_sao_mai",
                "vehicleId": "missing_vehicle",
                "driverName": "Tai xe Camel",
                "name": "Chuyen camel",
            },
        )

        assert response.status_code == 404

        created = client.post(
            "/api/v1/trips/check-in",
            json={"vehicleId": "veh_51f", "driverName": "Tai xe Camel"},
        )
        assert created.status_code == 200
        assert created.json()["trip"]["driverName"] == "Tai xe Camel"

    def test_device_check_in_endpoint_allows_null_trip(self, client):
        client.post("/api/v1/trips/trip_morning/checkout")

        response = client.post(
            "/api/v1/devices/dashcam-51f/passengers/check-in",
            json={"passenger_id": "psg_chi"},
        )

        assert response.status_code == 200
        assert response.json()["activeTrip"] is None
        assert response.json()["event"]["tripId"] is None

    def test_device_checkout_requires_passenger_id(self, client):
        response = client.post(
            "/api/v1/devices/dashcam-51f/passengers/check-out",
            json={"full_name": "Should not be created"},
        )

        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "PASSENGER_REQUIRED"

    def test_passenger_recognition_bad_mode_rejected_before_model_load(self, client):
        response = client.post(
            "/api/v1/passenger-flow/recognize",
            files={"frame": ("f.jpg", b"not an image", "image/jpeg")},
            data={"mode": "sideways"},
        )

        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "BAD_MODE"

    def test_passenger_recognition_unreadable_frame_rejected_before_model_load(self, client):
        response = client.post(
            "/api/v1/passenger-flow/recognize",
            files={"frame": ("f.jpg", b"not an image", "image/jpeg")},
            data={"mode": "checkin"},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "UNREADABLE_FRAME"

    def test_local_camera_start_status_and_stop(self, client, monkeypatch):
        service = FakeLocalCameraService()
        monkeypatch.setattr(api_main, "get_local_camera_service", lambda: service)
        monkeypatch.setattr(api_main, "_start_scan_session", lambda: 4)

        started = client.post(
            "/api/v1/passenger-flow/local-camera/start",
            json={"mode": "checkout"},
        )
        status = client.get("/api/v1/passenger-flow/local-camera/status")
        stopped = client.post("/api/v1/passenger-flow/local-camera/stop")

        assert started.status_code == 200
        assert started.json()["templateCount"] == 4
        assert started.json()["mode"] == "checkout"
        assert status.json()["running"] is True
        assert stopped.json()["running"] is False
        assert service.heartbeat_count == 1
        assert service.stop_count == 1

    def test_local_camera_repeated_start_does_not_reset_running_engine(
        self, client, monkeypatch
    ):
        service = FakeLocalCameraService()
        start_calls = []
        monkeypatch.setattr(api_main, "get_local_camera_service", lambda: service)
        monkeypatch.setattr(
            api_main,
            "_start_scan_session",
            lambda: start_calls.append(True) or 2,
        )
        monkeypatch.setattr(api_main, "_enrolled_ids", lambda: {"one", "two"})

        first = client.post(
            "/api/v1/passenger-flow/local-camera/start",
            json={"mode": "checkin"},
        )
        second = client.post(
            "/api/v1/passenger-flow/local-camera/start",
            json={"mode": "checkin"},
        )
        conflict = client.post(
            "/api/v1/passenger-flow/local-camera/start",
            json={"mode": "checkout"},
        )

        assert first.status_code == 200
        assert second.status_code == 200
        assert second.json()["templateCount"] == 2
        assert len(start_calls) == 1
        assert conflict.status_code == 409
        assert conflict.json()["detail"]["code"] == "CAMERA_MODE_CONFLICT"

    def test_local_camera_stream_uses_mjpeg_service(self, client, monkeypatch):
        service = FakeLocalCameraService()
        service.start("checkin")
        monkeypatch.setattr(api_main, "get_local_camera_service", lambda: service)

        response = client.get("/api/v1/passenger-flow/local-camera/stream")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "multipart/x-mixed-replace; boundary=frame"
        )
        assert b"jpeg" in response.content

    def test_local_camera_routes_reject_non_loopback_clients(self):
        request = type(
            "RemoteRequest",
            (),
            {"client": type("RemoteClient", (), {"host": "192.168.1.50"})()},
        )()

        with pytest.raises(api_main.HTTPException) as raised:
            api_main._require_loopback(request)

        assert raised.value.status_code == 403
        assert raised.value.detail["code"] == "LOCAL_CAMERA_LOOPBACK_ONLY"

    def test_local_camera_open_failure_is_recoverable(self, client, monkeypatch):
        service = FakeLocalCameraService(error="camera is busy")
        monkeypatch.setattr(api_main, "get_local_camera_service", lambda: service)
        monkeypatch.setattr(api_main, "_start_scan_session", lambda: 0)

        response = client.post(
            "/api/v1/passenger-flow/local-camera/start",
            json={"mode": "checkin"},
        )

        assert response.status_code == 503
        assert response.json()["detail"] == {
            "code": "LOCAL_CAMERA_UNAVAILABLE",
            "message": "camera is busy",
        }

    def test_face_registry_joins_passengers_and_keeps_orphans(
        self, client, template_store
    ):
        template_store.upsert(_template("psg_an"))
        template_store.upsert(_template("legacy_face", vectors=2))

        response = client.get("/api/v1/face-templates")

        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert body["vectorCount"] == 3
        assert body["linkedCount"] == 1
        assert body["orphanCount"] == 1
        linked = next(row for row in body["templates"] if row["subjectId"] == "psg_an")
        orphan = next(row for row in body["templates"] if row["subjectId"] == "legacy_face")
        assert linked["passenger"]["fullName"] == "Nguyen Minh An"
        assert orphan["passenger"] is None
        assert orphan["sampleCount"] == 0
        assert orphan["previewUrl"] is None

    def test_orphan_template_can_be_linked_to_unenrolled_passenger(
        self, client, template_store
    ):
        template_store.upsert(_template("legacy_face"))

        response = client.post(
            "/api/v1/face-templates/legacy_face/link",
            json={"passenger_id": "psg_binh"},
        )

        assert response.status_code == 200
        assert response.json()["subjectId"] == "psg_binh"
        assert response.json()["passenger"]["fullName"] == "Tran Gia Binh"
        assert template_store.get("legacy_face") is None
        assert template_store.get("psg_binh") is not None

    def test_face_registry_serves_retained_sample_images(self, client, template_store):
        jpeg = b"\xff\xd8retained-face\xff\xd9"
        template_store.replace_with_samples(
            _template("psg_an"),
            [
                FaceSampleWrite(
                    crop_jpeg=jpeg,
                    aligned_jpeg=jpeg,
                    pose="front",
                    quality_score=0.82,
                    source_filename="portrait.jpg",
                )
            ],
        )

        detail = client.get("/api/v1/face-templates/psg_an").json()

        assert detail["sampleCount"] == 1
        assert detail["previewUrl"].endswith("/crop")
        sample = detail["samples"][0]
        assert sample["originalFilename"] == "portrait.jpg"
        assert client.get(sample["cropUrl"]).content == jpeg
        assert client.get(sample["alignedUrl"]).content == jpeg
        passenger = client.get("/api/v1/passengers/psg_an").json()
        assert passenger["media"][0]["type"] == "face_validation_sample"
        assert passenger["media"][0]["cropUrl"] == sample["cropUrl"]
        assert passenger["media"][0]["alignedUrl"] == sample["alignedUrl"]
        assert (
            client.get(f"/api/v1/face-samples/{sample['sampleId']}/raw").status_code
            == 422
        )
