"""Tests for ArcFace alignment and multi-vector templates."""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.embed import (
    ARC_FACE_IMAGE_SIZE,
    ARC_FACE_REFERENCE_LANDMARKS,
    FaceTemplate,
    FaceTemplateVector,
    TemplateBuildInput,
    align_face,
    build_multi_vector_template,
    cosine_similarity,
    match_templates,
)


class FakeEmbedder:
    model_name = "fake-mobilefacenet"
    embedding_dim = 4

    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        # Deterministic tiny "embedding" derived from image statistics. Real
        # MobileFaceNet/RKNN adapters only need to satisfy the same interface.
        means = aligned_face.mean(axis=(0, 1)) / 255.0
        return np.array([means[0], means[1], means[2], 1.0], dtype=np.float32)


def test_align_face_returns_arcface_sized_crop():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    image[40:120, 40:120] = (20, 80, 160)
    landmarks = ARC_FACE_REFERENCE_LANDMARKS + np.array([24.0, 20.0], dtype=np.float32)

    aligned = align_face(image, landmarks)

    assert aligned.shape == (ARC_FACE_IMAGE_SIZE, ARC_FACE_IMAGE_SIZE, 3)
    assert aligned.mean() > 0


def test_template_vectors_are_l2_normalized():
    vector = FaceTemplateVector(
        angle="front",
        embedding=np.array([3.0, 4.0], dtype=np.float32),
        quality_score=90.0,
        timestamp_ms=100,
    )

    assert np.linalg.norm(vector.embedding) == pytest.approx(1.0)


def test_build_multi_vector_template_keeps_each_selected_angle():
    frames = [
        TemplateBuildInput(
            image=np.full((160, 160, 3), 80 + i * 30, dtype=np.uint8),
            landmarks=ARC_FACE_REFERENCE_LANDMARKS + np.array([24.0, 20.0], dtype=np.float32),
            angle=angle,
            quality_score=80.0 + i,
            timestamp_ms=i * 1000,
            image_id=f"frame_{i}",
        )
        for i, angle in enumerate(["front", "left", "right"])
    ]

    template = build_multi_vector_template("student_1", frames, FakeEmbedder())

    assert template.subject_id == "student_1"
    assert template.model_name == "fake-mobilefacenet"
    assert template.embedding_dim == 4
    assert [v.angle for v in template.vectors] == ["front", "left", "right"]


def test_template_round_trip_serializes_embeddings():
    template = FaceTemplate(
        subject_id="student_1",
        model_name="mobilefacenet_arcface",
        embedding_dim=3,
        vectors=[
            FaceTemplateVector(
                angle="front",
                embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                quality_score=90.0,
                timestamp_ms=100,
                image_id="front_1",
            )
        ],
    )

    restored = FaceTemplate.from_dict(template.to_dict())

    assert restored.subject_id == template.subject_id
    assert restored.vectors[0].image_id == "front_1"
    assert cosine_similarity(restored.vectors[0].embedding, template.vectors[0].embedding) == 1.0


def test_match_templates_uses_best_vector_not_mean():
    target = FaceTemplate(
        subject_id="student_1",
        model_name="m",
        embedding_dim=3,
        vectors=[
            FaceTemplateVector("front", np.array([1.0, 0.0, 0.0]), 90.0, 0),
            FaceTemplateVector("right", np.array([0.0, 1.0, 0.0]), 80.0, 1000),
        ],
    )
    other = FaceTemplate(
        subject_id="student_2",
        model_name="m",
        embedding_dim=3,
        vectors=[
            FaceTemplateVector("front", np.array([0.0, 0.0, 1.0]), 90.0, 0),
        ],
    )

    match = match_templates(
        np.array([0.0, 0.99, 0.01], dtype=np.float32),
        [target, other],
        min_similarity=0.8,
        min_margin=0.1,
    )

    assert match.accepted is True
    assert match.subject_id == "student_1"
    assert match.angle == "right"
    assert match.vector_index == 1


def test_match_rejects_when_margin_is_too_small():
    a = FaceTemplate(
        subject_id="a",
        model_name="m",
        embedding_dim=2,
        vectors=[FaceTemplateVector("front", np.array([1.0, 0.0]), 90.0, 0)],
    )
    b = FaceTemplate(
        subject_id="b",
        model_name="m",
        embedding_dim=2,
        vectors=[FaceTemplateVector("front", np.array([0.99, 0.1]), 90.0, 0)],
    )

    match = match_templates(np.array([1.0, 0.0]), [a, b], min_similarity=0.8, min_margin=0.1)

    assert match.accepted is False
    assert match.subject_id is None
