"""ArcFace-style 5-point face alignment.

MobileFaceNet/ArcFace models normally expect a 112x112 aligned face. The SCRFD
detector already gives the exact 5 landmarks needed for the standard similarity
transform, so alignment can stay model-agnostic and portable to RK3576 later.
"""

from __future__ import annotations

import cv2
import numpy as np

ARC_FACE_IMAGE_SIZE = 112

ARC_FACE_REFERENCE_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    *,
    image_size: int = ARC_FACE_IMAGE_SIZE,
) -> np.ndarray:
    """Return a 112x112 BGR aligned face crop.

    `landmarks` must follow the SCRFD/ArcFace 5-point order from `types.py`.
    The returned image keeps OpenCV's BGR channel order; model adapters own any
    RGB conversion or mean/std normalization required by their runtime.
    """

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be BGR HxWx3, got shape {image.shape}")
    if landmarks.shape != (5, 2):
        raise ValueError(f"landmarks must have shape (5, 2), got {landmarks.shape}")
    if image_size <= 0:
        raise ValueError("image_size must be positive")

    src = landmarks.astype(np.float32)
    dst = _reference_for_size(image_size)
    transform, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if transform is None:
        raise RuntimeError("cannot estimate face alignment transform")

    return cv2.warpAffine(
        image,
        transform,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _reference_for_size(image_size: int) -> np.ndarray:
    if image_size == ARC_FACE_IMAGE_SIZE:
        return ARC_FACE_REFERENCE_LANDMARKS
    scale = float(image_size) / ARC_FACE_IMAGE_SIZE
    return ARC_FACE_REFERENCE_LANDMARKS * scale
