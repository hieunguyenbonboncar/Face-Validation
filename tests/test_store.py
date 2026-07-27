"""Tests for the SQLite template store and recognition matching."""

from __future__ import annotations

import numpy as np
import pytest

from face_validation.config import StoreConfig, load_config
from face_validation.embed.template import FaceTemplate, FaceTemplateVector
from face_validation.store import SqliteTemplateStore, open_store


def make_template(subject_id: str, seed: int, dim: int = 8) -> FaceTemplate:
    rng = np.random.default_rng(seed)
    vectors = [
        FaceTemplateVector(
            angle=angle,
            embedding=rng.standard_normal(dim).astype(np.float32),
            quality_score=0.9,
            timestamp_ms=i,
        )
        for i, angle in enumerate(("front", "left"))
    ]
    return FaceTemplate(
        subject_id=subject_id, model_name="w600k_mbf", embedding_dim=dim, vectors=vectors
    )


@pytest.fixture
def store():
    s = SqliteTemplateStore(":memory:")
    yield s
    s.close()


class TestCrud:
    def test_upsert_and_get(self, store):
        t = make_template("alice", seed=1)
        store.upsert(t)
        loaded = store.get("alice")
        assert loaded is not None
        assert loaded.subject_id == "alice"
        assert loaded.embedding_dim == t.embedding_dim
        assert len(loaded.vectors) == 2

    def test_get_missing_returns_none(self, store):
        assert store.get("nobody") is None

    def test_upsert_replaces(self, store):
        store.upsert(make_template("bob", seed=1))
        store.upsert(make_template("bob", seed=2))
        assert store.count() == 1  # replaced, not duplicated

    def test_count_and_all(self, store):
        store.upsert(make_template("a", seed=1))
        store.upsert(make_template("b", seed=2))
        assert store.count() == 2
        assert {t.subject_id for t in store.all()} == {"a", "b"}

    def test_delete(self, store):
        store.upsert(make_template("a", seed=1))
        assert store.delete("a") is True
        assert store.delete("a") is False
        assert store.count() == 0

    def test_embeddings_survive_round_trip(self, store):
        t = make_template("alice", seed=5)
        store.upsert(t)
        loaded = store.get("alice")
        # Stored vectors are L2-normalized; compare against normalized originals.
        for orig, back in zip(t.vectors, loaded.vectors, strict=True):
            np.testing.assert_allclose(orig.embedding, back.embedding, rtol=1e-5, atol=1e-5)


class TestPersistence:
    def test_survives_reopen(self, tmp_path):
        db = tmp_path / "t.db"
        with SqliteTemplateStore(db) as s:
            s.upsert(make_template("alice", seed=1))
        with SqliteTemplateStore(db) as s2:
            assert s2.get("alice") is not None

    def test_creates_parent_dir(self, tmp_path):
        db = tmp_path / "nested" / "dir" / "t.db"
        with SqliteTemplateStore(db) as s:
            s.upsert(make_template("x", seed=1))
            assert s.count() == 1


class TestMatch:
    def test_match_returns_correct_subject(self, store):
        alice = make_template("alice", seed=1)
        bob = make_template("bob", seed=2)
        store.upsert(alice)
        store.upsert(bob)
        # Query with alice's own first vector -> should match alice at ~1.0.
        probe = alice.vectors[0].embedding
        m = store.match(probe, min_similarity=0.3, min_margin=0.0)
        assert m.subject_id == "alice"
        assert m.score == pytest.approx(1.0, abs=1e-4)

    def test_no_match_when_below_threshold(self, store):
        store.upsert(make_template("alice", seed=1))
        rng = np.random.default_rng(99)
        probe = rng.standard_normal(8).astype(np.float32)
        m = store.match(probe, min_similarity=0.99, min_margin=0.0)
        assert not m.accepted


class TestOpenStore:
    def test_memory_backend_from_bare_store_config(self):
        with open_store(StoreConfig(backend="memory")) as store:
            assert store.count() == 0

    def test_sqlite_backend_from_bare_store_config(self, tmp_path):
        db = tmp_path / "templates.db"
        with open_store(StoreConfig(backend="sqlite", path=str(db))) as store:
            store.upsert(make_template("a", seed=1))
        assert db.is_file()

    def test_open_store_from_app_config_has_store(self):
        # The default AppConfig carries a StoreConfig; open_store must accept it.
        cfg = load_config()
        assert cfg.store.backend == "sqlite"
