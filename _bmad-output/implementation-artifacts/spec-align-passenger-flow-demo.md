---
title: 'Align passenger flow demo with CMS guide'
type: 'feature'
created: '2026-07-28'
status: 'done'
review_loop_iteration: 0
baseline_commit: '8af654376eca7c1c2a1b1b97155e2d05ea022129'
context: []
---

<frozen-after-approval reason="human-owned intent - do not modify unless human renegotiates">

## Intent

**Problem:** The local passenger demo implements face enrollment and check-in/out, but several CMS guide flows are still missing or mismatched: passenger scans fail without an active trip, the driver cannot start a new trip, day view cannot select a date, passenger detail is fragmented, and passenger payloads do not expose face media.

**Approach:** Keep the local in-process demo architecture, extend it to mirror the production flow more closely, and surface the missing workflows in the existing single-page CMS demo.

## Boundaries & Constraints

**Always:** Preserve existing demo data model shape and endpoint naming style under `/api/v1`; keep face media served through protected sample endpoints; leave existing Face Recognition local camera behavior intact; keep empty-database startup valid.

**Ask First:** Adding a real production API integration, persistent passenger/trip database migration, or new third-party dependencies.

**Never:** Re-seed wiped passenger/template data, remove the face-template registry, or make face image folders public.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Passenger scan before driver trip | Device has vehicle but no active trip | Creates passenger event with `tripId: null`; auto-create still assigns vehicle | Unknown device/passenger still returns not found |
| Driver starts trip | Vehicle has no active trip | Creates active trip with generated id, started time, vehicle and driver context | Unknown vehicle returns not found |
| Driver starts trip twice | Vehicle already has an active trip | Returns the existing active trip with an idempotent marker | No duplicate active trip |
| Day board date selection | UI/API requests `day=YYYY-MM-DD` | Returns rows for trips started on that local date | Blank day defaults to today |
| Passenger detail | Open passenger from roster/trip | Shows profile, contacts, trip timeline, alarms, and face media links/images | Missing passenger returns 404 |

</frozen-after-approval>

## Code Map

- `src/face_validation/passenger_flow.py` -- local passenger, trip, event, alarm state machine.
- `src/face_validation/api/main.py` -- FastAPI demo endpoints and payload models.
- `src/face_validation/api/static/app.html` -- single-page CMS demo UI.
- `tests/test_passenger_flow.py` -- focused coverage for passenger flow API/store behavior.

## Tasks & Acceptance

**Execution:**
- [x] `src/face_validation/passenger_flow.py` -- allow no-active-trip passenger events, add start-trip behavior, enrich passenger face media.
- [x] `src/face_validation/api/main.py` -- expose trip check-in and passenger detail endpoints with face media.
- [x] `src/face_validation/api/static/app.html` -- add start-trip control, day picker, and passenger detail modal.
- [x] `tests/test_passenger_flow.py` -- cover no-active-trip scan, trip start idempotency, day filter, and media payload.

**Acceptance Criteria:**
- Given no active trip for the device vehicle, when check-in is posted, then an event is created with `tripId` null instead of `NO_ACTIVE_TRIP`.
- Given no active trip for a vehicle, when the driver start endpoint is posted, then an active trip is returned and appears in the UI.
- Given a selected date, when the day board loads, then it requests and renders rows for that date.
- Given a passenger with face samples, when passenger detail is opened, then face media is visible through sample URLs.

## Verification

**Commands:**
- `python -m pytest tests/test_passenger_flow.py -q` -- expected: pass.
- `python -m py_compile src/face_validation/api/main.py src/face_validation/passenger_flow.py` -- expected: pass.
- `node -e "<extract script and parse>"` -- expected: pass.

## Suggested Review Order

**Flow State**

- Driver trip start is idempotent and vehicle-scoped.
  [`passenger_flow.py:503`](../../src/face_validation/passenger_flow.py#L503)

- Device passenger events now allow `tripId=null` before driver start.
  [`passenger_flow.py:544`](../../src/face_validation/passenger_flow.py#L544)

- Open passenger state follows the vehicle, including pre-trip check-ins.
  [`passenger_flow.py:769`](../../src/face_validation/passenger_flow.py#L769)

- Day board filters by local operating date.
  [`passenger_flow.py:640`](../../src/face_validation/passenger_flow.py#L640)

**API Surface**

- Start-trip payload accepts snake_case and camelCase CMS styles.
  [`main.py:263`](../../src/face_validation/api/main.py#L263)

- Passenger detail payload exposes protected face media.
  [`main.py:359`](../../src/face_validation/api/main.py#L359)

- Driver check-in endpoint maps to the local trip state machine.
  [`main.py:557`](../../src/face_validation/api/main.py#L557)

**CMS UI**

- Dashboard exposes the driver start-trip action.
  [`app.html:77`](../../src/face_validation/api/static/app.html#L77)

- Day board now has a date picker and reload binding.
  [`app.html:123`](../../src/face_validation/api/static/app.html#L123)

- Passenger detail modal bundles profile, events, alarms, trip, and media.
  [`app.html:278`](../../src/face_validation/api/static/app.html#L278)

**Tests**

- Pre-trip check-in remains closeable after a trip starts.
  [`test_passenger_flow.py:172`](../../tests/test_passenger_flow.py#L172)

- Local-date day-board filtering is covered.
  [`test_passenger_flow.py:209`](../../tests/test_passenger_flow.py#L209)

- CamelCase start-trip payload and media payload are covered.
  [`test_passenger_flow.py:300`](../../tests/test_passenger_flow.py#L300)
