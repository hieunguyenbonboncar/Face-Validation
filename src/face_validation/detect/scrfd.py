"""SCRFD face detector on onnxruntime.

Post-processing follows the reference implementation in InsightFace: the model
emits, per FPN stride, a score map, a distance-to-box map, and a
distance-to-keypoint map, all relative to anchor centers laid out on the
feature grid.

Phase 6 will replace the ONNX session with an RKNN one. Only `_infer` should
need to change; keep everything else free of onnxruntime concepts.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from face_validation.config import DetectorConfig
from face_validation.types import BBox, Face

# Which (fmc, strides, num_anchors, has_kps) layout corresponds to how many
# output tensors the model exposes. Same table as InsightFace's SCRFD wrapper.
_LAYOUTS: dict[int, tuple[int, tuple[int, ...], int, bool]] = {
    6: (3, (8, 16, 32), 1, False),
    9: (3, (8, 16, 32), 2, True),
    10: (5, (8, 16, 32, 64, 128), 1, False),
    15: (5, (8, 16, 32, 64, 128), 2, True),
}


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Anchor centers + (left, top, right, bottom) distances -> (x1, y1, x2, y2)."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Anchor centers + per-keypoint (dx, dy) offsets -> (N, 5, 2) points."""
    n_pts = distance.shape[1] // 2
    out = np.empty((distance.shape[0], n_pts, 2), dtype=np.float32)
    for i in range(n_pts):
        out[:, i, 0] = points[:, 0] + distance[:, i * 2]
        out[:, i, 1] = points[:, 1] + distance[:, i * 2 + 1]
    return out


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Plain greedy IoU NMS. Boxes are (N, 4) as (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / np.maximum(1e-9, areas[i] + areas[rest] - inter)
        order = rest[iou <= threshold]
    return keep


class ScrfdDetector:
    def __init__(self, cfg: DetectorConfig, model_path: str | Path) -> None:
        self._cfg = cfg
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"detector model not found: {path}\nRun: python tools/download_models.py"
            )

        opts = ort.SessionOptions()
        if cfg.intra_op_threads > 0:
            opts.intra_op_num_threads = cfg.intra_op_threads
        self._session = ort.InferenceSession(str(path), opts, providers=cfg.providers)

        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]

        n_out = len(self._output_names)
        if n_out not in _LAYOUTS:
            raise RuntimeError(
                f"unexpected SCRFD output count {n_out}; expected one of {sorted(_LAYOUTS)}"
            )
        self._fmc, self._strides, self._num_anchors, self._has_kps = _LAYOUTS[n_out]
        if not self._has_kps:
            raise RuntimeError(
                "this SCRFD model does not emit keypoints; the pipeline needs the "
                "5-landmark ('bnkps') variant"
            )

        self._input_size = self._resolve_input_size()
        in_w, in_h = self._input_size
        # Anchor centers are laid out on a grid of exactly input/stride cells.
        # If a stride does not divide the input size, the model's feature map
        # rounds up while our grid rounds down, and from the second row onward
        # every prediction gets paired with the wrong anchor center. The result
        # is boxes that look almost right and drift — far worse than a crash.
        for stride in self._strides:
            if in_w % stride or in_h % stride:
                raise ValueError(
                    f"detector input size {in_w}x{in_h} is not divisible by FPN stride {stride}; "
                    f"choose a det_size that is a multiple of {max(self._strides)}"
                )
        # Anchor centers depend only on the input size, which is fixed for the
        # lifetime of the session. Building them once per stride saves a
        # meshgrid allocation on every single frame.
        self._anchor_cache: dict[int, np.ndarray] = {}

    def _resolve_input_size(self) -> tuple[int, int]:
        """Return (width, height) the model expects."""
        shape = self._session.get_inputs()[0].shape  # (N, C, H, W)
        h, w = shape[2], shape[3]
        if isinstance(h, int) and isinstance(w, int):
            return w, h
        return self._cfg.det_size  # dynamic axes -> caller decides

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def _anchor_centers(self, stride: int, height: int, width: int) -> np.ndarray:
        cached = self._anchor_cache.get(stride)
        if cached is not None:
            return cached
        ys, xs = np.mgrid[:height, :width]
        centers = np.stack([xs, ys], axis=-1).astype(np.float32) * stride
        centers = centers.reshape(-1, 2)
        if self._num_anchors > 1:
            centers = np.repeat(centers, self._num_anchors, axis=0)
        self._anchor_cache[stride] = centers
        return centers

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Aspect-preserving resize onto a top-left-anchored canvas.

        Letterboxing to the top-left (rather than centering) is what InsightFace
        does, and it keeps the mapping back to source coordinates a single
        scalar divide with no offset.
        """
        in_w, in_h = self._input_size
        src_h, src_w = image.shape[:2]
        scale = min(in_w / src_w, in_h / src_h)
        new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        return blob, scale

    def _infer(self, blob: np.ndarray) -> list[np.ndarray]:
        return self._session.run(self._output_names, {self._input_name: blob})

    def detect(self, image: np.ndarray) -> list[Face]:
        """Detect faces in a BGR image. Returns faces sorted by area, largest first."""
        blob, scale = self._preprocess(image)
        outputs = self._infer(blob)

        in_w, in_h = self._input_size
        all_boxes: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        for idx, stride in enumerate(self._strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + self._fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + self._fmc * 2].reshape(-1, 10) * stride

            grid_h, grid_w = in_h // stride, in_w // stride
            centers = self._anchor_centers(stride, grid_h, grid_w)

            # Belt and braces: the divisibility check at load time should make
            # this impossible, but a mismatch here means every decoded box is
            # silently wrong, so it is worth one comparison per stride.
            if centers.shape[0] != scores.shape[0]:
                raise RuntimeError(
                    f"stride {stride}: model produced {scores.shape[0]} predictions but the "
                    f"anchor grid has {centers.shape[0]} centers"
                )

            pos = np.where(scores >= self._cfg.score_threshold)[0]
            if pos.size == 0:
                continue

            all_boxes.append(_distance2bbox(centers[pos], bbox_preds[pos]))
            all_kps.append(_distance2kps(centers[pos], kps_preds[pos]))
            all_scores.append(scores[pos])

        if not all_boxes:
            return []

        boxes = np.concatenate(all_boxes, axis=0) / scale
        kps = np.concatenate(all_kps, axis=0) / scale
        scores = np.concatenate(all_scores, axis=0)

        keep = _nms(boxes, scores, self._cfg.nms_threshold)

        faces = [
            Face(
                bbox=BBox(*(float(v) for v in boxes[i])),
                landmarks=kps[i].astype(np.float32),
                det_score=float(scores[i]),
            )
            for i in keep
        ]
        faces.sort(key=lambda f: f.bbox.area, reverse=True)
        return faces
