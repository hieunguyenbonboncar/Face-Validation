"""Concrete ArcFace / MobileFaceNet embedder on onnxruntime.

Implements the `FaceEmbedder` protocol used by `template.py`, turning a 112x112
aligned BGR crop (from `align_face`) into a 512-D embedding.

Preprocessing matches how InsightFace trained these models — BGR->RGB, mean
127.5, scale 1/127.5, NCHW. Getting this wrong does not error; it just produces
embeddings that quietly match nobody, so it is fixed here and covered by the
real-model tests (self-similarity ~1.0, different people clearly lower).

Phase 6 swaps this ONNX session for an RKNN one; only `_infer` should change.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from face_validation.config import PROJECT_ROOT, EmbedConfig
from face_validation.embed.align import ARC_FACE_IMAGE_SIZE

_INPUT_MEAN = 127.5
_INPUT_STD = 127.5


def preprocess(aligned_face: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    """Build the NCHW input blob for an aligned 112x112 BGR uint8 crop.

    Extracted and public so a test can pin the exact contract — BGR->RGB and
    (v - 127.5) / 127.5 — which a silent channel-order or normalization flip
    would otherwise leave undetected.
    """
    if aligned_face.ndim != 3 or aligned_face.shape[2] != 3:
        raise ValueError(f"aligned_face must be BGR HxWx3, got shape {aligned_face.shape}")
    if aligned_face.dtype != np.uint8:
        # The models were trained on 0-255 pixels; a float [0,1] crop would be
        # normalized to nonsense and match nobody, silently. Fail instead.
        raise ValueError(f"aligned_face must be uint8 (0-255), got dtype {aligned_face.dtype}")
    return cv2.dnn.blobFromImage(
        aligned_face,
        1.0 / _INPUT_STD,
        input_size,
        (_INPUT_MEAN, _INPUT_MEAN, _INPUT_MEAN),
        swapRB=True,  # BGR -> RGB, as the models were trained
    )


class OnnxFaceEmbedder:
    """ArcFace-style embedder. Satisfies the `FaceEmbedder` protocol."""

    def __init__(self, cfg: EmbedConfig, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"embedding model not found: {path}\nRun: python tools/download_models.py"
            )
        opts = ort.SessionOptions()
        if cfg.intra_op_threads > 0:
            opts.intra_op_num_threads = cfg.intra_op_threads
        self._session = ort.InferenceSession(str(path), opts, providers=cfg.providers)
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        self._model_name = cfg.model_name

        out_shape = self._session.get_outputs()[0].shape  # (1, dim)
        self._dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else 512

        in_shape = self._session.get_inputs()[0].shape  # (N, 3, H, W)
        h, w = in_shape[2], in_shape[3]
        self._input_size = (
            (int(w), int(h))
            if isinstance(h, int) and isinstance(w, int)
            else (ARC_FACE_IMAGE_SIZE, ARC_FACE_IMAGE_SIZE)
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def _infer(self, blob: np.ndarray) -> np.ndarray:
        return self._session.run([self._output_name], {self._input_name: blob})[0]

    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        """Return the raw (un-normalized) 512-D embedding for a 112x112 BGR crop.

        Normalization is intentionally left to the template layer, which stores
        L2-normalized vectors — doing it in one place avoids double-normalizing.
        """
        blob = preprocess(aligned_face, self._input_size)
        out = self._infer(blob)
        return np.asarray(out, dtype=np.float32).reshape(-1)


def build_embedder(cfg, *, resolve_path=None) -> OnnxFaceEmbedder:
    """Construct an embedder from an AppConfig or EmbedConfig.

    Accepts the full AppConfig (uses cfg.embed + cfg.resolve_path) or a bare
    EmbedConfig with an explicit resolver, so the API service and tools can both
    build it the same way.
    """
    embed_cfg = getattr(cfg, "embed", cfg)
    if resolve_path is None and hasattr(cfg, "resolve_path"):
        resolve_path = cfg.resolve_path
    if resolve_path is not None:
        model_path = resolve_path(embed_cfg.model_path)
    else:
        # No resolver (a bare EmbedConfig): resolve relative paths against the
        # project root, never the current working directory, so the embedder
        # loads the same model regardless of where the process was launched.
        p = Path(embed_cfg.model_path)
        model_path = p if p.is_absolute() else PROJECT_ROOT / p
    return OnnxFaceEmbedder(embed_cfg, model_path)
