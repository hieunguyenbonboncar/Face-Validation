"""HTTP-level smoke tests for the FastAPI app via TestClient.

These exercise the real request path (routing, form parsing, error codes) without
a running server. The image-enrollment test drives the real detector + embedder
end to end over HTTP, so it is skipped when the models are absent.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from face_validation.api import main as api_main  # noqa: E402
from face_validation.config import load_config  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # Point the store at a throwaway DB and use the memory backend so the test
    # never touches the real data/ directory. We patch the cached components.
    cfg = load_config()
    model_ok = cfg.resolve_path(cfg.embed.model_path).is_file()
    if not model_ok:
        pytest.skip("embedding model not available")

    from face_validation.embed.onnx_embedder import build_embedder
    from face_validation.store import SqliteTemplateStore

    store = SqliteTemplateStore(":memory:")
    embedder = build_embedder(cfg)

    api_main._components.cache_clear()
    api_main.get_validation_service.cache_clear()
    api_main.get_image_enrollment_service.cache_clear()
    api_main._components = lambda: (cfg, embedder, store)  # type: ignore[assignment]

    with TestClient(api_main.app) as c:
        yield c

    store.close()


def _jpg_bytes(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


class TestHealth:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_enroll_page_served(self, client):
        r = client.get("/enroll")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert 'type="file"' in r.text
        assert "/api/v1/face-image/enroll" in r.text


class TestVideoEndpoint:
    def test_unsupported_extension_rejected(self, client):
        r = client.post(
            "/api/v1/face-video/validate",
            files={"video": ("clip.txt", b"not a video", "text/plain")},
        )
        assert r.status_code == 415
        assert r.json()["detail"]["code"] == "UNSUPPORTED_FORMAT"


class TestImageEnrollEndpoint:
    def test_unsupported_image_extension_rejected(self, client):
        r = client.post(
            "/api/v1/face-image/enroll",
            files=[("images", ("a.txt", b"x", "text/plain"))],
            data={"student_id": "s1"},
        )
        assert r.status_code == 415

    def test_student_id_required(self, client):
        img = _jpg_bytes(np.full((480, 480, 3), 120, dtype=np.uint8))
        r = client.post(
            "/api/v1/face-image/enroll",
            files=[("images", ("a.jpg", img, "image/jpeg"))],
        )
        assert r.status_code == 422  # missing required form field

    def test_blank_student_id_rejected(self, client):
        img = _jpg_bytes(np.full((480, 480, 3), 120, dtype=np.uint8))
        r = client.post(
            "/api/v1/face-image/enroll",
            files=[("images", ("a.jpg", img, "image/jpeg"))],
            data={"student_id": "   "},
        )
        assert r.status_code == 422
        assert r.json()["detail"]["code"] == "MISSING_STUDENT_ID"

    def test_too_many_images_rejected(self, client):
        img = _jpg_bytes(np.full((64, 64, 3), 120, dtype=np.uint8))
        files = [("images", (f"{i}.jpg", img, "image/jpeg")) for i in range(20)]
        r = client.post(
            "/api/v1/face-image/enroll", files=files, data={"student_id": "s1"}
        )
        assert r.status_code == 413
        assert r.json()["detail"]["code"] == "TOO_MANY_IMAGES"

    def test_faceless_image_reports_no_face(self, client):
        # A flat image has no face -> per-image NO_FACE, batch not passed.
        img = _jpg_bytes(np.full((480, 480, 3), 120, dtype=np.uint8))
        r = client.post(
            "/api/v1/face-image/enroll",
            files=[("images", ("a.jpg", img, "image/jpeg"))],
            data={"student_id": "s1"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["passed"] is False
        assert body["images"][0]["reason"] == "NO_FACE"

    def test_real_face_image_enrolls(self, client):
        path = os.path.join(os.environ.get("TEMP", "/tmp"), "claude", "fv_testimg", "lena.jpg")
        if not os.path.isfile(path):
            pytest.skip("sample image not available")
        image = cv2.resize(cv2.imread(path), (640, 640))
        r = client.post(
            "/api/v1/face-image/enroll",
            files=[("images", ("lena.jpg", _jpg_bytes(image), "image/jpeg"))],
            data={"student_id": "lena"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["subjectId"] == "lena"
        assert len(body["images"]) == 1
        if body["passed"]:
            assert body["enrolledTemplate"]["persisted"] is True
