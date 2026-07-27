"""Tests for face alignment correctness and the ONNX ArcFace embedder.

The alignment test is the important one: it proves the transform actually maps
the input landmarks onto the ArcFace template, the step that fails silently and
corrupts every embedding when it is subtly wrong.

The embedder tests need the real model (models/w600k_mbf.onnx) and are skipped if
it is absent. Semantic checks (same person ~1.0, different people low) are proven
end-to-end by tools/verify_enrollment.py; here we cover runtime wiring and
determinism.
"""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import load_config
from face_validation.embed.align import (
    ARC_FACE_IMAGE_SIZE,
    ARC_FACE_REFERENCE_LANDMARKS,
    align_face,
)

MODEL_PATH = load_config().resolve_path(load_config().embed.model_path)
_MODEL_MISSING = not MODEL_PATH.is_file()


class TestAlignmentCorrectness:
    def test_landmarks_map_onto_template(self):
        """Draw a bright dot at each source landmark, align, and check each dot
        lands near its ArcFace template position. If the similarity transform is
        wrong, the dots land elsewhere and this fails."""
        import cv2

        image = np.zeros((400, 400, 3), dtype=np.uint8)
        # An arbitrary rotated + scaled + shifted arrangement of the 5 points.
        src = np.array(
            [[150, 170], [250, 150], [205, 210], [165, 275], [245, 260]],
            dtype=np.float32,
        )
        for x, y in src:
            cv2.circle(image, (int(x), int(y)), 4, (255, 255, 255), -1)

        aligned = align_face(image, src)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

        for tx, ty in ARC_FACE_REFERENCE_LANDMARKS:
            # A small window around each template point must contain the dot.
            x0, y0 = int(round(tx)), int(round(ty))
            patch = gray[max(0, y0 - 4) : y0 + 5, max(0, x0 - 4) : x0 + 5]
            assert patch.max() > 120, f"no landmark near template point ({tx:.0f}, {ty:.0f})"

    def test_output_size(self):
        image = np.full((300, 300, 3), 128, dtype=np.uint8)
        lmk = np.array(
            [[100, 120], [200, 120], [150, 160], [110, 210], [190, 210]], dtype=np.float32
        )
        aligned = align_face(image, lmk)
        assert aligned.shape == (ARC_FACE_IMAGE_SIZE, ARC_FACE_IMAGE_SIZE, 3)


class TestPreprocess:
    """Pin the exact ArcFace input contract so a silent channel-order or
    normalization flip fails loudly. No model needed."""

    def test_channel_order_and_normalization(self):
        from face_validation.embed.onnx_embedder import preprocess

        # A single distinct BGR pixel tiled to 112x112: B=10, G=20, R=30.
        img = np.empty((112, 112, 3), dtype=np.uint8)
        img[:, :] = (10, 20, 30)  # BGR
        blob = preprocess(img, (112, 112))  # (1, 3, 112, 112)

        # swapRB -> channel 0 is R(30), 1 is G(20), 2 is B(10), each (v-127.5)/127.5.
        assert blob.shape == (1, 3, 112, 112)
        assert blob[0, 0, 0, 0] == pytest.approx((30 - 127.5) / 127.5)
        assert blob[0, 1, 0, 0] == pytest.approx((20 - 127.5) / 127.5)
        assert blob[0, 2, 0, 0] == pytest.approx((10 - 127.5) / 127.5)

    def test_rejects_float_input(self):
        from face_validation.embed.onnx_embedder import preprocess

        with pytest.raises(ValueError, match="uint8"):
            preprocess(np.zeros((112, 112, 3), dtype=np.float32), (112, 112))

    def test_rejects_non_bgr(self):
        from face_validation.embed.onnx_embedder import preprocess

        with pytest.raises(ValueError, match="BGR"):
            preprocess(np.zeros((112, 112), dtype=np.uint8), (112, 112))


@pytest.fixture(scope="module")
def embedder():
    from face_validation.embed.onnx_embedder import build_embedder

    return build_embedder(load_config())


def _face_crop(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)


@pytest.mark.skipif(_MODEL_MISSING, reason="embedding model not downloaded")
class TestOnnxEmbedder:
    def test_dim_is_512(self, embedder):
        assert embedder.embedding_dim == 512

    def test_embed_shape_and_finite(self, embedder):
        out = embedder.embed(_face_crop())
        assert out.shape == (512,)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))

    def test_deterministic(self, embedder):
        crop = _face_crop(seed=7)
        a = embedder.embed(crop)
        b = embedder.embed(crop.copy())
        np.testing.assert_array_equal(a, b)

    def test_different_inputs_give_different_embeddings(self, embedder):
        a = embedder.embed(_face_crop(seed=1))
        b = embedder.embed(_face_crop(seed=2))
        assert not np.array_equal(a, b)

    def test_rejects_non_bgr_input(self, embedder):
        with pytest.raises(ValueError):
            embedder.embed(np.zeros((112, 112), dtype=np.uint8))

    def test_integrates_with_template_layer(self, embedder):
        """A frame embedded and stored in a template must match itself at ~1.0."""
        from face_validation.embed.template import (
            TemplateBuildInput,
            build_multi_vector_template,
        )

        image = np.full((200, 200, 3), 100, dtype=np.uint8)
        # Put some texture so the embedding is not a degenerate constant vector.
        image[50:150, 50:150] = np.random.default_rng(0).integers(
            0, 255, (100, 100, 3), dtype=np.uint8
        )
        lmk = np.array([[80, 90], [120, 90], [100, 110], [85, 140], [115, 140]], dtype=np.float32)
        frame = TemplateBuildInput(
            image=image, landmarks=lmk, angle="front", quality_score=0.9, timestamp_ms=0
        )
        template = build_multi_vector_template("s1", [frame], embedder)
        assert template.embedding_dim == 512
        # The stored (normalized) vector matches the same raw embedding at 1.0.
        raw = embedder.embed(align_face(image, lmk))
        sim, _ = template.best_similarity(raw)
        assert sim == pytest.approx(1.0, abs=1e-4)
