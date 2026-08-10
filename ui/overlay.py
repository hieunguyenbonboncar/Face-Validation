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
