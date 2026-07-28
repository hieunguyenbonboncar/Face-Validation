---
title: 'Passenger face template library'
type: 'feature'
created: '2026-07-28'
status: 'done'
review_loop_iteration: 0
baseline_commit: '09db72c3705b52e996b3c40c41c93d1aaa8154bc'
context: []
---

<frozen-after-approval reason="human-owned intent - do not modify unless human renegotiates">

## Intent

**Problem:** The CMS only shows a total template count. Operators cannot tell which Passenger owns each template, inspect its vectors and quality, or see the accepted face images used by Face Validation.

**Approach:** Make Passenger the canonical identity for the CMS, expose a joined biometric registry, and persist privacy-conscious face crops plus aligned images for successful future enrollments. Existing templates remain readable and explicitly show that no source image is available.

## Boundaries & Constraints

**Always:** Preserve existing templates; keep template/vector terminology distinct; join by `passengerId == subjectId`; store only a face crop and aligned crop; protect file lookup against path traversal; replace a Passenger's gallery only after a successful enrollment.

**Ask First:** Adding an external object store, authentication system, or destructive migration.

**Never:** Store raw embedding arrays in API responses; claim legacy images exist when they were never retained; delete unrelated roster/demo/test data; make biometric files public through a broad static mount.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Enrolled Passenger | Template subject matches Passenger | Registry shows name, vector count, poses, quality and gallery | N/A |
| Orphan template | Template has no Passenger | Registry keeps it visible with an unlinked warning | Offer no fabricated Passenger |
| Legacy template | Template exists without face samples | Metadata is visible and gallery says no retained image | N/A |
| New enrollment | Accepted Face Validation images | Template and face gallery are replaced together after success | Failed validation preserves old template/gallery |
| Face image request | Valid sample id and variant | Return JPEG crop or aligned face | Unknown id/variant returns 404/422 |

</frozen-after-approval>

## Code Map

- `src/face_validation/store/sqlite_store.py` -- template metadata and face-sample persistence.
- `src/face_validation/image_enrollment.py` -- successful enrollment hook that prepares privacy-conscious crops.
- `src/face_validation/api/main.py` -- registry and protected image endpoints; Passenger join.
- `src/face_validation/api/static/app.html` -- biometric registry, detail gallery and Passenger thumbnails.
- `tests/test_store.py` -- sample persistence and replacement behavior.
- `tests/test_passenger_flow.py` -- registry API joins, orphan and legacy behavior.

## Tasks & Acceptance

**Execution:**
- [x] `src/face_validation/store/sqlite_store.py` -- migrate `face_samples`, persist image files atomically, expose template records and samples.
- [x] `src/face_validation/image_enrollment.py` -- write accepted crops only after a passing enrollment.
- [x] `src/face_validation/api/main.py` -- add registry list/detail/image endpoints joined to Passenger.
- [x] `src/face_validation/api/static/app.html` -- add face-data navigation, summary, filters, detail gallery and thumbnails.
- [x] `tests/test_store.py`, `tests/test_passenger_flow.py` -- cover persistence, joins, legacy templates and image serving.

**Acceptance Criteria:**
- Given the current six templates, when the registry loads, then all six subject IDs are shown with 11 vectors in total and unmatched IDs are marked unlinked.
- Given a successful new Face Validation enrollment, when the registry is refreshed, then accepted face crops appear for that Passenger.
- Given a Passenger with a retained sample, when the Passenger list loads, then its thumbnail and sample count are visible.
- Given a failed re-enrollment, when the registry is refreshed, then the previous gallery remains unchanged.

## Spec Change Log

## Design Notes

`templates` remains one active multi-vector row per subject. `face_samples` is subordinate metadata keyed by generated sample ID. Image binaries stay outside SQLite to avoid inflating and locking the recognition database; only server-controlled relative paths are persisted.

## Verification

**Commands:**
- `python -m pytest -q -p no:cacheprovider --basetemp=.pytest_tmp_face_gallery` -- expected: all tests pass.
- `python -m ruff check .` -- expected: no lint errors.
- JavaScript parse check with Node -- expected: app script compiles.

**Manual checks (if no CLI):**
- Open the CMS at desktop and mobile sizes; verify registry table, detail gallery, empty legacy state and Passenger thumbnail layout do not overlap.

## Suggested Review Order

**Registry Contract**

- Start with model-independent CMS access and Passenger-joined template summaries.
  [`main.py:88`](../../src/face_validation/api/main.py#L88)

- Review list, detail, relink, and protected sample-image endpoints together.
  [`main.py:535`](../../src/face_validation/api/main.py#L535)

**Biometric Persistence**

- See the backward-compatible sample schema and server-controlled path model.
  [`sqlite_store.py:32`](../../src/face_validation/store/sqlite_store.py#L32)

- Follow transactional gallery replacement before subject reassignment behavior.
  [`sqlite_store.py:101`](../../src/face_validation/store/sqlite_store.py#L101)

- Compare still-image and video enrollment gallery preparation.
  [`image_enrollment.py:170`](../../src/face_validation/image_enrollment.py#L170)

**Operator Experience**

- Enter through the new face-data view and responsive registry surface.
  [`app.html:87`](../../src/face_validation/api/static/app.html#L87)

- Review filtering, safe row binding, details, gallery, and orphan linking.
  [`app.html:219`](../../src/face_validation/api/static/app.html#L219)

**Passenger State**

- Check invalid scan guards and latest-event day-board folding.
  [`passenger_flow.py:472`](../../src/face_validation/passenger_flow.py#L472)

**Verification**

- Storage tests cover migration, replacement rollback, path safety, and relinking.
  [`test_store.py:166`](../../tests/test_store.py#L166)

- API tests cover Passenger joins, legacy templates, image serving, and guards.
  [`test_passenger_flow.py:208`](../../tests/test_passenger_flow.py#L208)

- Video enrollment proves retained samples stay synchronized with its template.
  [`test_video_validation.py:304`](../../tests/test_video_validation.py#L304)
