"""Face embedding and multi-vector template utilities."""

from face_validation.embed.align import (
    ARC_FACE_IMAGE_SIZE,
    ARC_FACE_REFERENCE_LANDMARKS,
    align_face,
)
from face_validation.embed.onnx_embedder import OnnxFaceEmbedder, build_embedder
from face_validation.embed.template import (
    FaceTemplate,
    FaceTemplateVector,
    TemplateBuildInput,
    TemplateMatch,
    build_multi_vector_template,
    cosine_similarity,
    l2_normalize,
    match_templates,
)

__all__ = [
    "ARC_FACE_IMAGE_SIZE",
    "ARC_FACE_REFERENCE_LANDMARKS",
    "FaceTemplate",
    "FaceTemplateVector",
    "OnnxFaceEmbedder",
    "TemplateBuildInput",
    "TemplateMatch",
    "align_face",
    "build_embedder",
    "build_multi_vector_template",
    "cosine_similarity",
    "l2_normalize",
    "match_templates",
]
