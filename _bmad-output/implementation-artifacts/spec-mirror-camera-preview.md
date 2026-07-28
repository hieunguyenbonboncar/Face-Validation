---
title: 'Mirror camera preview'
type: 'feature'
created: '2026-07-28'
status: 'done'
route: 'one-shot'
---

# Mirror camera preview

## Intent

**Problem:** Camera preview appeared opposite to a mirror, making positioning unnatural.

**Approach:** Mirror the user-facing preview while keeping recognition frames unchanged, and remap overlay boxes through object-fit cover scaling without mirroring text.

## Suggested Review Order

- Mirror preview from one explicit UI state and request the front camera.
  [`app.html:105`](../../src/face_validation/api/static/app.html#L105)

- Remap recognition boxes through cover scaling and horizontal reflection.
  [`app.html:339`](../../src/face_validation/api/static/app.html#L339)
