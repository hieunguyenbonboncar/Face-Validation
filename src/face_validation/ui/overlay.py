"""Debug overlay for the OpenCV preview window.

This is a *view*: it reads a FrameResult and draws. It never decides anything.
Nothing under `face_validation/` outside this package may import it, and it must
never be on the path to an enrollment decision — when the real UI arrives in
Phase 6 this file is thrown away, and nothing else may go with it.

All text is English on purpose: cv2.putText renders Hershey fonts only, which
have no Vietnamese diacritics and would show mojibake.
"""

from __future__ import annotations

import cv2
import numpy as np

from face_validation.enroll.guide import GuideAlignment, GuideRegion, GuideState
from face_validation.events import EnrollState, SessionUpdate
from face_validation.pipeline import FrameResult

_GREEN = (80, 220, 100)
_RED = (60, 60, 235)
_AMBER = (60, 190, 245)
_WHITE = (245, 245, 245)
_GREY = (150, 150, 150)
_PANEL_BG = (32, 32, 32)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _put(img: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.45) -> None:
    cv2.putText(img, text, org, _FONT, scale, color, 1, cv2.LINE_AA)


def _draw_panel(img: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.65) -> None:
    """Translucent backdrop so text stays readable over a bright scene."""
    x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x2 <= x or y2 <= y:
        return
    roi = img[y:y2, x:x2]
    cv2.addWeighted(np.full_like(roi, _PANEL_BG, dtype=np.uint8), alpha, roi, 1 - alpha, 0, roi)


def draw_guide(
    canvas: np.ndarray,
    region: GuideRegion,
    alignment: GuideAlignment,
    *,
    show_hint: bool = True,
) -> None:
    """Draw the placement oval and, unless suppressed, the alignment hint.

    Green ring = aligned; amber = adjust. The ring is dimmed while off so it
    reads as a target, not an error. This is drawn first, behind the face box.

    `show_hint` is turned off in enrollment mode: there the session's guidance
    banner is the single source of instructions, and the guide's own hint (which
    only knows about alignment) would contradict it — e.g. "Hold still" under the
    ring while the banner says "Slowly look up".
    """
    aligned = alignment.aligned
    color = _GREEN if aligned else _AMBER
    center = (int(round(region.cx)), int(round(region.cy)))
    axes = (int(round(region.rx)), int(round(region.ry)))

    # A faint filled halo when aligned gives an unmistakable "locked in" cue.
    if aligned:
        overlay_layer = canvas.copy()
        cv2.ellipse(overlay_layer, center, axes, 0, 0, 360, color, -1)
        cv2.addWeighted(overlay_layer, 0.12, canvas, 0.88, 0, canvas)

    cv2.ellipse(canvas, center, axes, 0, 0, 360, color, 3 if aligned else 2)

    # Hint centered just below the oval, unless there is no face at all (then
    # the metrics panel already says "no face").
    if show_hint and alignment.state != GuideState.NO_FACE:
        hint = alignment.state.hint
        (tw, _), _ = cv2.getTextSize(hint, _FONT, 0.7, 2)
        tx = int(region.cx - tw / 2)
        ty = int(region.cy + region.ry + 34)
        _draw_panel(canvas, tx - 12, ty - 22, tw + 24, 30, alpha=0.5)
        _put(canvas, hint, (tx, ty), color, 0.7)


def draw_faces(canvas: np.ndarray, result: FrameResult) -> None:
    for face in result.faces:
        is_primary = result.primary is not None and face is result.primary
        if is_primary:
            color = _GREEN if result.accepted else _RED
        else:
            color = _GREY
        x1, y1, x2, y2 = face.bbox.as_int_tuple()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if is_primary else 1)
        for px, py in face.landmarks.astype(int):
            cv2.circle(canvas, (int(px), int(py)), 2, color, -1)
        _put(canvas, f"{face.det_score:.2f}", (x1, max(14, y1 - 6)), color)


def draw_score_bar(canvas: np.ndarray, result: FrameResult) -> None:
    """Big score bar at the bottom — the one thing readable from across a room."""
    h, w = canvas.shape[:2]
    bar_w, bar_h = int(w * 0.6), 22
    x, y = (w - bar_w) // 2, h - bar_h - 18

    _draw_panel(canvas, x - 4, y - 4, bar_w + 8, bar_h + 8, alpha=0.55)
    cv2.rectangle(canvas, (x, y), (x + bar_w, y + bar_h), _GREY, 1)

    score = result.score
    fill = int(bar_w * max(0.0, min(1.0, score)))
    color = _GREEN if result.accepted else _AMBER
    if fill > 0:
        cv2.rectangle(canvas, (x, y), (x + fill, y + bar_h), color, -1)

    label = f"SCORE {score:.3f}" if result.accepted else "REJECTED"
    _put(canvas, label, (x + 8, y + 16), _WHITE, 0.55)


def draw_metrics_panel(canvas: np.ndarray, result: FrameResult) -> None:
    if result.report is None:
        _draw_panel(canvas, 8, 8, 240, 34)
        _put(canvas, "no face detected", (16, 30), _AMBER, 0.5)
        return

    report = result.report
    m = report.metrics
    lines: list[tuple[str, tuple[int, int, int]]] = []

    lines.append(("-- metrics --", _WHITE))
    lines.append((f"size      {m.face_size_ratio:.3f}", _GREY))
    lines.append((f"margin    {m.edge_margin_ratio:+.3f}", _GREY))
    lines.append((f"center    {m.centering:.3f}", _GREY))
    lines.append((f"roll      {m.roll_deg:+.1f} deg", _GREY))
    lines.append((f"motion    {m.motion:.2f} iod/s", _GREY))
    if m.sharpness is not None:
        lines.append((f"sharp     {m.sharpness:.1f}", _GREY))
    if m.brightness is not None:
        lines.append((f"bright    {m.brightness:.1f}", _GREY))
    if m.contrast is not None:
        lines.append((f"contrast  {m.contrast:.1f}", _GREY))

    lines.append(("", _GREY))
    lines.append(("-- gates --", _WHITE))
    for gate in report.gates:
        lines.append(
            (f"{'OK  ' if gate.passed else 'FAIL'} {gate.name}", _GREEN if gate.passed else _RED)
        )

    if report.score is not None:
        lines.append(("", _GREY))
        lines.append(("-- components --", _WHITE))
        for name, value in report.score.components.items():
            weight = report.score.used_weights.get(name, 0.0)
            lines.append((f"{name:<11}{value:.2f} w{weight:.2f}", _GREY))

    panel_h = 14 + len(lines) * 15
    _draw_panel(canvas, 8, 8, 250, panel_h)
    for i, (text, color) in enumerate(lines):
        if text:
            _put(canvas, text, (16, 26 + i * 15), color)


def draw_status_bar(canvas: np.ndarray, fps: float, result: FrameResult) -> None:
    w = canvas.shape[1]
    detect_ms = result.timings_ms.get("detect", 0.0)
    quality_ms = result.timings_ms.get("quality", 0.0)
    pose_ms = result.timings_ms.get("pose", 0.0)
    text = (
        f"{fps:5.1f} FPS | det {detect_ms:4.1f} | qual {quality_ms:4.1f} | pose {pose_ms:4.1f} ms"
    )
    _draw_panel(canvas, w - 340, 8, 332, 26)
    _put(canvas, text, (w - 332, 26), _GREEN if fps >= 15.0 else _AMBER, 0.45)


def draw_pose_panel(canvas: np.ndarray, result: FrameResult) -> None:
    """Yaw/pitch/roll readout plus the active bucket, top-right under the status
    bar. This is the panel the Phase 2 DoD is checked against."""
    w = canvas.shape[1]
    x, y, panel_w = w - 340, 40, 332
    _draw_panel(canvas, x, y, panel_w, 78)

    if result.pose is None:
        _put(canvas, "pose: --", (x + 8, y + 22), _AMBER, 0.5)
        return

    p = result.pose
    _put(canvas, f"yaw   {p.yaw:+6.1f}", (x + 8, y + 20), _WHITE, 0.5)
    _put(canvas, f"pitch {p.pitch:+6.1f}", (x + 8, y + 38), _WHITE, 0.5)
    _put(canvas, f"roll  {p.roll:+6.1f}", (x + 8, y + 56), _WHITE, 0.5)

    bucket = result.bucket if result.bucket else "(dead zone)"
    color = _GREEN if result.bucket else _GREY
    _put(canvas, f"bucket: {bucket}", (x + 150, y + 20), color, 0.55)


def draw_bucket_strip(canvas: np.ndarray, result: FrameResult, bucket_names: list[str]) -> None:
    """A row of all buckets with the active one lit. Makes it obvious at a
    glance whether turning the head lights up LEFT / FRONTAL / RIGHT in order."""
    if not bucket_names:
        return
    h, w = canvas.shape[:2]
    cell_w, cell_h, gap = 92, 26, 6
    total = len(bucket_names) * (cell_w + gap) - gap
    x0, y = (w - total) // 2, h - cell_h - 52

    for i, name in enumerate(bucket_names):
        x = x0 + i * (cell_w + gap)
        active = name == result.bucket
        color = _GREEN if active else _GREY
        _draw_panel(canvas, x, y, cell_w, cell_h, alpha=0.7 if active else 0.5)
        cv2.rectangle(canvas, (x, y), (x + cell_w, y + cell_h), color, 2 if active else 1)
        _put(canvas, name, (x + 8, y + 18), color if active else _WHITE, 0.45)


def draw_guidance_banner(canvas: np.ndarray, update: SessionUpdate) -> None:
    """Big instruction across the top — the one thing the passenger reads."""
    text = update.guidance.message
    if not text:
        return
    w = canvas.shape[1]
    if update.state == EnrollState.DONE:
        color = _GREEN
    elif update.state == EnrollState.FAILED:
        color = _RED
    else:
        color = _WHITE
    (tw, th), _ = cv2.getTextSize(text, _FONT, 0.9, 2)
    x = (w - tw) // 2
    _draw_panel(canvas, x - 20, 44, tw + 40, th + 22, alpha=0.6)
    cv2.putText(canvas, text, (x, 44 + th + 8), _FONT, 0.9, color, 2, cv2.LINE_AA)


def draw_progress_strip(canvas: np.ndarray, update: SessionUpdate) -> None:
    """Per-bucket progress: filled buckets solid green, others show count/target."""
    progress = update.progress
    if not progress:
        return
    h, w = canvas.shape[:2]
    cell_w, cell_h, gap = 104, 34, 8
    total = len(progress) * (cell_w + gap) - gap
    x0, y = (w - total) // 2, h - cell_h - 52

    for i, p in enumerate(progress):
        x = x0 + i * (cell_w + gap)
        if p.filled:
            color, alpha = _GREEN, 0.75
        elif p.captured > 0:
            color, alpha = _AMBER, 0.6
        else:
            color, alpha = _GREY, 0.5
        _draw_panel(canvas, x, y, cell_w, cell_h, alpha=alpha)
        cv2.rectangle(canvas, (x, y), (x + cell_w, y + cell_h), color, 2 if p.filled else 1)
        _put(canvas, p.name, (x + 8, y + 15), color, 0.42)
        _put(canvas, f"{p.captured}/{p.target}", (x + 8, y + 29), _WHITE, 0.42)


def render(
    result: FrameResult,
    fps: float,
    bucket_names: list[str] | None = None,
    guide: tuple[GuideRegion, GuideAlignment] | None = None,
    session_update: SessionUpdate | None = None,
) -> np.ndarray:
    """Return a new BGR image with all overlays drawn.

    When `session_update` is given the enrollment UI (guidance banner + progress)
    replaces the plain Phase 2 bucket strip.
    """
    canvas = result.frame.image.copy()
    if guide is not None:
        # In enrollment mode the session banner owns the instructions, so the
        # guide draws the ring only, not its own (possibly contradictory) hint.
        draw_guide(canvas, guide[0], guide[1], show_hint=session_update is None)
    draw_faces(canvas, result)
    draw_metrics_panel(canvas, result)
    draw_status_bar(canvas, fps, result)
    draw_pose_panel(canvas, result)
    if session_update is not None:
        draw_guidance_banner(canvas, session_update)
        draw_progress_strip(canvas, session_update)
    else:
        draw_bucket_strip(canvas, result, bucket_names or [])
    draw_score_bar(canvas, result)
    return canvas


def render_recognition(image, tracked_faces, fps: float, template_count: int) -> np.ndarray:
    """Draw recognition boxes + names for the live identify flow.

    Green box with a name = confirmed identity; amber "?" = a face being embedded
    but not yet matched/confirmed; grey = detected but too small to embed.
    """
    canvas = image.copy()
    h, w = canvas.shape[:2]

    for tf in tracked_faces:
        x1, y1, x2, y2 = tf.bbox.as_int_tuple()
        if tf.subject_id is not None:
            color = _GREEN
            label = f"{tf.subject_id}  {tf.score:.2f}"
        elif tf.attempted:
            color = _AMBER
            label = "unknown"
        else:
            color = _GREY
            label = ""

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if label:
            (tw, th), _ = cv2.getTextSize(label, _FONT, 0.6, 2)
            ly = y1 - 8 if y1 - 8 - th > 0 else y2 + th + 8
            _draw_panel(canvas, x1, ly - th - 6, tw + 12, th + 12, alpha=0.6)
            cv2.putText(canvas, label, (x1 + 6, ly), _FONT, 0.6, color, 2, cv2.LINE_AA)

    identified = sum(1 for tf in tracked_faces if tf.subject_id is not None)
    status = (
        f"{fps:5.1f} FPS | faces {len(tracked_faces)} | identified {identified} "
        f"| enrolled {template_count}"
    )
    _draw_panel(canvas, 8, 8, 380, 26)
    _put(canvas, status, (16, 26), _GREEN if fps >= 15.0 else _AMBER, 0.45)
    if template_count == 0:
        _put(canvas, "no enrolled templates - run enrollment first", (16, 50), _AMBER, 0.5)
    return canvas
