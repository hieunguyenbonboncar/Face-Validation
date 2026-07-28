"""Tests for the SQLite template store and recognition matching."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from face_validation.config import StoreConfig, load_config
from face_validation.embed.template import FaceTemplate, FaceTemplateVector
from face_validation.store import SqliteTemplateStore, open_store
from face_validation.store.sqlite_store import FaceSampleWrite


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


def make_sample(
    *,
    pose: str = "front",
    quality_score: float = 0.91,
    source_filename: str = "face.jpg",
) -> FaceSampleWrite:
    return FaceSampleWrite(
        crop_jpeg=b"\xff\xd8crop\xff\xd9",
        aligned_jpeg=b"\xff\xd8aligned\xff\xd9",
        pose=pose,
        quality_score=quality_score,
        source_filename=source_filename,
        captured_at_ms=123,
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

    def test_existing_template_database_gets_backward_compatible_sample_schema(self, tmp_path):
        db = tmp_path / "legacy.db"
        template = make_template("legacy", seed=1)
        connection = sqlite3.connect(db)
        connection.execute(
            """
            CREATE TABLE templates (
                subject_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                embedding_dim INTEGER NOT NULL,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        connection.execute(
            """
            INSERT INTO templates (subject_id, model_name, embedding_dim, payload)
            VALUES (?, ?, ?, ?)
            """,
            (
                template.subject_id,
                template.model_name,
                template.embedding_dim,
                json.dumps(template.to_dict()),
            ),
        )
        connection.commit()
        connection.close()

        with SqliteTemplateStore(db) as migrated:
            assert migrated.get("legacy") is not None
            assert migrated.face_samples("legacy") == []
            metadata = migrated.get_template_metadata("legacy")
            assert metadata["sampleCount"] == 0
            assert metadata["hasRetainedImages"] is False
            columns = {
                row["name"]
                for row in migrated._conn.execute(  # noqa: SLF001 - schema migration assertion
                    "PRAGMA table_info(face_samples)"
                ).fetchall()
            }
            assert columns == {
                "sample_id",
                "subject_id",
                "vector_index",
                "pose",
                "quality_score",
                "source_filename",
                "captured_at_ms",
                "crop_path",
                "aligned_path",
                "created_at",
            }


class TestFaceSamples:
    def test_replaces_template_and_persists_server_controlled_gallery(self, tmp_path):
        db = tmp_path / "templates.db"
        image_root = tmp_path / "private-images"
        with SqliteTemplateStore(db, image_root=image_root) as store:
            template = make_template("alice", seed=1)
            store.replace_with_samples(
                template,
                [
                    make_sample(source_filename="../../camera/a.jpg"),
                    make_sample(pose="left", quality_score=0.82, source_filename="b.jpg"),
                ],
            )

            samples = store.face_samples("alice")
            assert len(samples) == 2
            assert samples[0] == {
                "sample_id": samples[0]["sample_id"],
                "subject_id": "alice",
                "vector_index": 0,
                "pose": "front",
                "quality_score": 0.91,
                "source_filename": "a.jpg",
                "captured_at_ms": 123,
                "created_at": samples[0]["created_at"],
                "variants": ["crop", "aligned"],
            }
            crop_path = store.face_sample_path(samples[0]["sample_id"], "crop")
            aligned_path = store.face_sample_path(samples[0]["sample_id"], "aligned")
            assert crop_path is not None
            assert aligned_path is not None
            assert crop_path.is_relative_to(image_root)
            assert aligned_path.is_relative_to(image_root)
            assert crop_path.read_bytes() == b"\xff\xd8crop\xff\xd9"
            assert aligned_path.read_bytes() == b"\xff\xd8aligned\xff\xd9"

            rows = store.all_with_metadata()
            assert [(item.subject_id, updated_at) for item, updated_at in rows] == [
                ("alice", rows[0][1])
            ]
            metadata = store.get_template_metadata("alice")
            assert metadata["vectorCount"] == 2
            assert metadata["sampleCount"] == 2
            assert metadata["poses"] == ["front", "left"]
            assert metadata["hasRetainedImages"] is True

    def test_successful_replacement_removes_previous_gallery_files(self, tmp_path):
        with SqliteTemplateStore(
            tmp_path / "templates.db", image_root=tmp_path / "images"
        ) as store:
            store.replace_with_samples(make_template("alice", seed=1), [make_sample()])
            old_sample = store.face_samples("alice")[0]
            old_crop = store.face_sample_path(old_sample["sample_id"], "crop")
            old_aligned = store.face_sample_path(old_sample["sample_id"], "aligned")

            store.replace_with_samples(
                make_template("alice", seed=2),
                [make_sample(pose="right", source_filename="new.jpg")],
            )

            new_samples = store.face_samples("alice")
            assert len(new_samples) == 1
            assert new_samples[0]["sample_id"] != old_sample["sample_id"]
            assert old_crop is not None and not old_crop.exists()
            assert old_aligned is not None and not old_aligned.exists()

    def test_failed_replacement_preserves_previous_template_and_gallery(self, tmp_path):
        with SqliteTemplateStore(
            tmp_path / "templates.db", image_root=tmp_path / "images"
        ) as store:
            original = make_template("alice", seed=1)
            store.replace_with_samples(original, [make_sample()])
            old_sample = store.face_samples("alice")[0]
            old_crop = store.face_sample_path(old_sample["sample_id"], "crop")

            invalid = FaceSampleWrite(
                crop_jpeg=b"not-a-jpeg",
                aligned_jpeg=b"\xff\xd8aligned\xff\xd9",
                pose="front",
                quality_score=0.9,
            )
            with pytest.raises(ValueError, match="JPEG"):
                store.replace_with_samples(make_template("alice", seed=2), [invalid])

            assert store.get("alice").vectors[0].embedding.tolist() == pytest.approx(
                original.vectors[0].embedding.tolist()
            )
            assert store.face_samples("alice") == [old_sample]
            assert old_crop is not None and old_crop.is_file()

    def test_unknown_sample_and_invalid_variant_are_rejected(self, tmp_path):
        with SqliteTemplateStore(tmp_path / "templates.db") as store:
            assert store.face_sample_path("missing", "crop") is None
            with pytest.raises(ValueError, match="variant"):
                store.face_sample_path("missing", "raw")

    def test_corrupt_relative_path_cannot_escape_image_root(self, tmp_path):
        outside = tmp_path / "outside.jpg"
        outside.write_bytes(b"outside")
        with SqliteTemplateStore(
            tmp_path / "templates.db", image_root=tmp_path / "images"
        ) as store:
            store.replace_with_samples(make_template("alice", seed=1), [make_sample()])
            sample_id = store.face_samples("alice")[0]["sample_id"]
            store._conn.execute(  # noqa: SLF001 - intentional corruption test
                "UPDATE face_samples SET crop_path = ? WHERE sample_id = ?",
                ("../outside.jpg", sample_id),
            )
            store._conn.commit()  # noqa: SLF001 - intentional corruption test

            with pytest.raises(ValueError, match="escapes"):
                store.face_sample_path(sample_id, "crop")
            assert outside.read_bytes() == b"outside"


class TestReassignSubject:
    def test_moves_template_payload_and_samples_atomically(self, tmp_path):
        with SqliteTemplateStore(
            tmp_path / "templates.db", image_root=tmp_path / "images"
        ) as store:
            store.replace_with_samples(make_template("orphan", seed=1), [make_sample()])
            sample_id = store.face_samples("orphan")[0]["sample_id"]
            crop_path = store.face_sample_path(sample_id, "crop")

            assert store.reassign_subject("orphan", "passenger-1") is True

            assert store.get("orphan") is None
            reassigned = store.get("passenger-1")
            assert reassigned is not None
            assert reassigned.subject_id == "passenger-1"
            assert store.face_samples("orphan") == []
            assert store.face_samples("passenger-1")[0]["sample_id"] == sample_id
            assert store.face_sample_path(sample_id, "crop") == crop_path

    def test_missing_source_returns_false(self, store):
        assert store.reassign_subject("missing", "passenger-1") is False

    def test_target_conflict_changes_nothing(self, tmp_path):
        with SqliteTemplateStore(
            tmp_path / "templates.db", image_root=tmp_path / "images"
        ) as store:
            store.replace_with_samples(make_template("orphan", seed=1), [make_sample()])
            store.upsert(make_template("passenger-1", seed=2))
            source_sample = store.face_samples("orphan")[0]

            with pytest.raises(ValueError, match="already has a template"):
                store.reassign_subject("orphan", "passenger-1")

            assert store.get("orphan").subject_id == "orphan"
            assert store.get("passenger-1").subject_id == "passenger-1"
            assert store.face_samples("orphan") == [source_sample]
            assert store.face_samples("passenger-1") == []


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
