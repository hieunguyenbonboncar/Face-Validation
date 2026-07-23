"""Multi-vector face templates.

Enrollment keeps several pose-diverse embeddings per student instead of
averaging them into one vector. Matching uses the best cosine score across the
student's vectors, which is more robust when the bus camera sees a face from a
side or vertical angle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from face_validation.embed.align import align_face


class FaceEmbedder(Protocol):
    """Runtime adapter for MobileFaceNet/ArcFace ONNX or RKNN models."""

    @property
    def model_name(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def embed(self, aligned_face: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class TemplateBuildInput:
    image: np.ndarray
    landmarks: np.ndarray
    angle: str
    quality_score: float
    timestamp_ms: int
    image_id: str = ""


@dataclass(frozen=True)
class FaceTemplateVector:
    angle: str
    embedding: np.ndarray
    quality_score: float
    timestamp_ms: int
    image_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "embedding", l2_normalize(self.embedding))
        if not self.angle:
            raise ValueError("angle must not be empty")
        if self.timestamp_ms < 0:
            raise ValueError("timestamp_ms must be >= 0")

    @property
    def dim(self) -> int:
        return int(self.embedding.shape[0])

    def to_dict(self) -> dict:
        return {
            "angle": self.angle,
            "embedding": self.embedding.astype(float).tolist(),
            "qualityScore": float(self.quality_score),
            "timestampMs": int(self.timestamp_ms),
            "imageId": self.image_id,
        }

    @staticmethod
    def from_dict(data: dict) -> FaceTemplateVector:
        return FaceTemplateVector(
            angle=str(data["angle"]),
            embedding=np.asarray(data["embedding"], dtype=np.float32),
            quality_score=float(data["qualityScore"]),
            timestamp_ms=int(data["timestampMs"]),
            image_id=str(data.get("imageId", "")),
        )


@dataclass(frozen=True)
class FaceTemplate:
    subject_id: str
    model_name: str
    embedding_dim: int
    vectors: list[FaceTemplateVector] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.subject_id:
            raise ValueError("subject_id must not be empty")
        if not self.model_name:
            raise ValueError("model_name must not be empty")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if not self.vectors:
            raise ValueError("FaceTemplate requires at least one vector")
        for vector in self.vectors:
            if vector.dim != self.embedding_dim:
                raise ValueError(
                    f"vector dim {vector.dim} does not match template dim {self.embedding_dim}"
                )

    def best_similarity(self, query_embedding: np.ndarray) -> tuple[float, int]:
        query = l2_normalize(query_embedding)
        scores = [cosine_similarity(query, vector.embedding) for vector in self.vectors]
        best_idx = int(np.argmax(scores))
        return float(scores[best_idx]), best_idx

    def mean_embedding(self) -> np.ndarray:
        return l2_normalize(np.mean([v.embedding for v in self.vectors], axis=0))

    def to_dict(self) -> dict:
        return {
            "subjectId": self.subject_id,
            "modelName": self.model_name,
            "embeddingDim": self.embedding_dim,
            "vectors": [vector.to_dict() for vector in self.vectors],
        }

    @staticmethod
    def from_dict(data: dict) -> FaceTemplate:
        vectors = [FaceTemplateVector.from_dict(v) for v in data["vectors"]]
        return FaceTemplate(
            subject_id=str(data["subjectId"]),
            model_name=str(data["modelName"]),
            embedding_dim=int(data["embeddingDim"]),
            vectors=vectors,
        )


@dataclass(frozen=True)
class TemplateMatch:
    subject_id: str | None
    score: float
    margin: float
    vector_index: int
    angle: str
    accepted: bool

    def to_dict(self) -> dict:
        return {
            "subjectId": self.subject_id,
            "score": float(self.score),
            "margin": float(self.margin),
            "vectorIndex": int(self.vector_index),
            "angle": self.angle,
            "accepted": self.accepted,
        }


def build_multi_vector_template(
    subject_id: str,
    frames: list[TemplateBuildInput],
    embedder: FaceEmbedder,
    *,
    model_name: str | None = None,
) -> FaceTemplate:
    """Align each selected frame, embed it, and keep all vectors."""

    if not frames:
        raise ValueError("frames must not be empty")

    vectors: list[FaceTemplateVector] = []
    for frame in frames:
        aligned = align_face(frame.image, frame.landmarks)
        embedding = embedder.embed(aligned)
        vectors.append(
            FaceTemplateVector(
                angle=frame.angle,
                embedding=embedding,
                quality_score=frame.quality_score,
                timestamp_ms=frame.timestamp_ms,
                image_id=frame.image_id,
            )
        )

    embedding_dim = int(vectors[0].embedding.shape[0])
    return FaceTemplate(
        subject_id=subject_id,
        model_name=model_name or embedder.model_name,
        embedding_dim=embedding_dim,
        vectors=vectors,
    )


def match_templates(
    query_embedding: np.ndarray,
    templates: list[FaceTemplate],
    *,
    min_similarity: float,
    min_margin: float = 0.0,
) -> TemplateMatch:
    """Find the best subject by max cosine over each multi-vector template."""

    if not templates:
        return TemplateMatch(
            subject_id=None,
            score=0.0,
            margin=0.0,
            vector_index=-1,
            angle="",
            accepted=False,
        )

    ranked: list[tuple[float, FaceTemplate, int]] = []
    for template in templates:
        score, vector_idx = template.best_similarity(query_embedding)
        ranked.append((score, template, vector_idx))
    ranked.sort(key=lambda item: item[0], reverse=True)

    best_score, best_template, best_idx = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else -1.0
    margin = best_score - second_score
    best_vector = best_template.vectors[best_idx]
    accepted = best_score >= min_similarity and margin >= min_margin
    return TemplateMatch(
        subject_id=best_template.subject_id if accepted else None,
        score=float(best_score),
        margin=float(margin),
        vector_index=best_idx,
        angle=best_vector.angle,
        accepted=accepted,
    )


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("embedding must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("embedding must contain only finite values")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("embedding norm is zero")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    aa = l2_normalize(a)
    bb = l2_normalize(b)
    if aa.shape != bb.shape:
        raise ValueError(f"embedding dims differ: {aa.shape[0]} vs {bb.shape[0]}")
    return float(np.dot(aa, bb))
