---
title: 'Local camera recognition service'
type: 'feature'
created: '2026-07-28'
status: 'done'
review_loop_iteration: 0
baseline_commit: '4adebda3b038f57f5c8b14751de7f9ddcfe2c465'
context: []
---

<frozen-after-approval reason="human-owned intent - do not modify unless human renegotiates">

## Intent

**Problem:** The recognition screen currently lets the browser own the webcam, compress each frame, and upload it to a REST endpoint. This adds avoidable encoding, transport, and polling work even though the whole demo runs on one local machine.

**Approach:** Move webcam ownership and the recognition loop into a local Python service built from the repo's existing `WebcamSource` and `RecognitionEngine`. The browser will start or stop that service, display its local MJPEG stream, and read lightweight recognition state without uploading camera frames.

## Boundaries & Constraints

**Always:** Reuse the existing capture, detector, embedder, tracker, template store, and passenger check-in/out logic. Keep one camera owner and one recognition loop at a time. Release the webcam on stop, startup failure, and application shutdown. Keep the mirrored view and ensure boxes/text are rendered in the same coordinate system as the captured frame.

**Ask First:** Adding a new production dependency; changing recognition thresholds, voting behavior, database schema, or configured webcam index.

**Never:** Run face detection or ONNX inference in browser JavaScript; send captured browser frames to the server; open a second webcam handle; reimplement the existing recognition engine; expose the camera beyond localhost.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Start scan | Camera available, valid mode | Python service opens configured webcam, reloads templates, resets tracking, and begins recognition | Return ready state and template count |
| Recognize passenger | Stable recognized face linked to a passenger | Mark check-in/out once and publish face plus event state | Existing idempotency prevents duplicate events |
| Camera unavailable | Camera busy, missing, or permission denied | Service remains stopped and camera handle is released | UI receives a clear local-camera error |
| Stop scan | Running service | Background loop ends, webcam is released, stream and result state stop updating | Stop is idempotent |
| App shutdown | Service running | Camera and worker thread close before cached stores are torn down | Shutdown completes without leaked worker |

</frozen-after-approval>

## Code Map

- `src/face_validation/capture/webcam.py` -- existing OpenCV webcam source and mirror behavior.
- `src/face_validation/recognize/engine.py` -- existing frame-level detection, matching, and tracking.
- `src/face_validation/api/main.py` -- composition root, lifecycle, local stream/control routes, and passenger event integration.
- `src/face_validation/api/static/app.html` -- current browser camera/upload loop to replace with local stream controls.
- `tests/test_passenger_flow.py` -- API-level recognition and passenger event coverage.

## Tasks & Acceptance

**Execution:**
- [x] `src/face_validation/local_camera_recognition.py` -- add a thread-safe service that owns `WebcamSource`, processes frames through `RecognitionEngine`, renders overlays, stores the latest JPEG/state, and releases resources deterministically.
- [x] `src/face_validation/api/main.py` -- compose the local service, add start/stop/status/MJPEG routes, reuse passenger event logic, and stop the service during lifespan shutdown.
- [x] `src/face_validation/api/static/app.html` -- replace `getUserMedia`, canvas capture, and per-frame upload with the local stream and lightweight status updates.
- [x] `tests/test_local_camera_recognition.py` and API tests -- cover start/stop, camera failure, event idempotency, stream state, and cleanup using fakes.

**Acceptance Criteria:**
- Given the local demo is open, when the operator starts recognition, then no browser camera permission is requested and no frame upload request is made.
- Given the configured webcam is available, when recognition runs, then preview, face overlay, identity, score, and check-in/out result update from the repo service.
- Given the operator stops recognition or the app shuts down, when cleanup completes, then the webcam can be opened again by another process.
- Given the camera cannot open, when start is attempted, then the UI shows the error and remains in a recoverable stopped state.

## Spec Change Log

## Design Notes

The HTTP boundary remains only because a browser cannot import or call Python objects directly. Heavy frame movement is reduced to a localhost MJPEG response, while camera acquisition and recognition occur in-process. Control and result payloads stay small and do not contain uploaded image data.

## Verification

**Commands:**
- `python -m pytest tests/test_local_camera_recognition.py tests/test_passenger_flow.py -q` -- expected: service and API behavior pass with fake camera/engine.
- `python -m pytest -q` -- expected: no regression in enrollment, recognition, storage, or passenger flow.
- `git diff --check` -- expected: no whitespace errors.

**Manual checks (if no CLI):**
- Open the local demo, start and stop both modes, verify no browser camera permission prompt, mirrored preview, correct labels/events, and camera release after stop.

## Suggested Review Order

**Composition And Security**

- Compose one local camera owner with the shared engine and lifecycle.
  [`main.py:173`](../../src/face_validation/api/main.py#L173)

- Restrict camera control and stream access to loopback clients.
  [`main.py:728`](../../src/face_validation/api/main.py#L728)

- Make repeated starts idempotent and mode conflicts explicit.
  [`main.py:747`](../../src/face_validation/api/main.py#L747)

**Camera Worker**

- Own capture, recognition, retained events, and MJPEG state in one service.
  [`local_camera_recognition.py:36`](../../src/face_validation/local_camera_recognition.py#L36)

- Serialize inference and stop before passenger side effects.
  [`local_camera_recognition.py:235`](../../src/face_validation/local_camera_recognition.py#L235)

- Bound shutdown and retain retryable camera-release state.
  [`local_camera_recognition.py:322`](../../src/face_validation/local_camera_recognition.py#L322)

**Browser Binding**

- Serialize UI transitions and stream only service-rendered frames.
  [`app.html:322`](../../src/face_validation/api/static/app.html#L322)

- Poll heartbeat, retained events, and external-stop state.
  [`app.html:339`](../../src/face_validation/api/static/app.html#L339)

- Release abandoned sessions and reconnect bounded stream failures.
  [`app.html:370`](../../src/face_validation/api/static/app.html#L370)

**Verification**

- Cover engine locking, lease expiry, cleanup, and retained events.
  [`test_local_camera_recognition.py:274`](../../tests/test_local_camera_recognition.py#L274)

- Cover route lifecycle, idempotent start, stream, and loopback access.
  [`test_passenger_flow.py:252`](../../tests/test_passenger_flow.py#L252)
