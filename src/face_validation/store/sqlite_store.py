"""SQLite-backed template store for local deployment.

Templates remain one JSON row per subject. Retained enrollment images live in a
server-controlled directory beside the database; SQLite stores only generated
relative paths and metadata.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from face_validation.embed.template import FaceTemplate
from face_validation.store.base import TemplateStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS templates (
    subject_id    TEXT PRIMARY KEY,
    model_name    TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    payload       TEXT NOT NULL,
    updated_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS face_samples (
    sample_id       TEXT PRIMARY KEY,
    subject_id      TEXT NOT NULL,
    vector_index    INTEGER NOT NULL,
    pose            TEXT NOT NULL,
    quality_score   REAL NOT NULL,
    source_filename TEXT NOT NULL DEFAULT '',
    captured_at_ms  INTEGER NOT NULL DEFAULT 0,
    crop_path       TEXT NOT NULL,
    aligned_path    TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY(subject_id) REFERENCES templates(subject_id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    UNIQUE(subject_id, vector_index)
);

CREATE INDEX IF NOT EXISTS idx_face_samples_subject
ON face_samples(subject_id, vector_index);
"""

@dataclass(frozen=True)
class FaceSampleWrite:
    """One accepted enrollment image ready for durable persistence."""

    crop_jpeg: bytes
    aligned_jpeg: bytes
    pose: str
    quality_score: float
    source_filename: str = ""
    captured_at_ms: int = 0


class SqliteTemplateStore(TemplateStore):
    def __init__(self, db_path: str | Path, *, image_root: str | Path | None = None) -> None:
        self._path = str(db_path)
        self._temporary_images: tempfile.TemporaryDirectory[str] | None = None
        if self._path != ":memory:":
            db_file = Path(self._path)
            db_file.parent.mkdir(parents=True, exist_ok=True)
            default_image_root = db_file.parent / f"{db_file.stem}_face_samples"
        else:
            self._temporary_images = tempfile.TemporaryDirectory(
                prefix="face-validation-samples-"
            )
            default_image_root = Path(self._temporary_images.name)

        self._image_root = Path(image_root or default_image_root).resolve()
        # check_same_thread=False permits API worker threads to share this store;
        # the lock below still serializes all connection and filesystem access.
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    @property
    def image_root(self) -> Path:
        return self._image_root

    def upsert(self, template: FaceTemplate) -> None:
        """Insert or replace a template without changing its retained gallery."""

        payload = json.dumps(template.to_dict())
        with self._lock:
            self._upsert_template(template, payload)
            self._conn.commit()

    def replace_with_samples(
        self, template: FaceTemplate, samples: list[FaceSampleWrite]
    ) -> None:
        """Atomically replace a subject's template and retained image gallery.

        New files are staged before the transaction. Database rows never point
        at partial files, and the previous gallery is removed only after commit.
        A failure leaves the old template, rows, and image files intact.
        """

        prepared = self._prepare_samples(template.subject_id, samples)
        staging_dir = prepared[0]["staging_dir"] if prepared else None
        final_paths: list[Path] = []
        old_paths: list[str] = []

        try:
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                old_rows = self._conn.execute(
                    "SELECT crop_path, aligned_path FROM face_samples WHERE subject_id = ?",
                    (template.subject_id,),
                ).fetchall()
                old_paths = [
                    row[key]
                    for row in old_rows
                    for key in ("crop_path", "aligned_path")
                ]

                self._image_root.mkdir(parents=True, exist_ok=True)
                for item in prepared:
                    for variant in ("crop", "aligned"):
                        final_path = self._resolve_relative_path(item[f"{variant}_path"])
                        final_path.parent.mkdir(parents=True, exist_ok=True)
                        Path(item[f"staged_{variant}"]).replace(final_path)
                        final_paths.append(final_path)

                self._upsert_template(template, json.dumps(template.to_dict()))
                self._conn.execute(
                    "DELETE FROM face_samples WHERE subject_id = ?", (template.subject_id,)
                )
                self._conn.executemany(
                    """
                    INSERT INTO face_samples (
                        sample_id, subject_id, vector_index, pose, quality_score,
                        source_filename, captured_at_ms, crop_path, aligned_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            item["sample_id"],
                            template.subject_id,
                            item["vector_index"],
                            item["pose"],
                            item["quality_score"],
                            item["source_filename"],
                            item["captured_at_ms"],
                            item["crop_path"],
                            item["aligned_path"],
                        )
                        for item in prepared
                    ],
                )
                self._conn.commit()
        except Exception:
            with self._lock:
                if self._conn.in_transaction:
                    self._conn.rollback()
            for path in final_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)

        self._delete_relative_files(old_paths)

    # Name kept explicit for callers that think in gallery operations.
    replace_subject_gallery = replace_with_samples

    def get(self, subject_id: str) -> FaceTemplate | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM templates WHERE subject_id = ?", (subject_id,)
            ).fetchone()
        if row is None:
            return None
        return FaceTemplate.from_dict(json.loads(row["payload"]))

    def all(self) -> list[FaceTemplate]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM templates ORDER BY subject_id"
            ).fetchall()
        return [FaceTemplate.from_dict(json.loads(row["payload"])) for row in rows]

    def all_with_metadata(self) -> list[tuple[FaceTemplate, str]]:
        """Return templates plus their SQLite update timestamp."""

        with self._lock:
            rows = self._conn.execute(
                "SELECT payload, updated_at FROM templates ORDER BY subject_id"
            ).fetchall()
        return [
            (FaceTemplate.from_dict(json.loads(row["payload"])), str(row["updated_at"]))
            for row in rows
        ]

    def list_template_metadata(self) -> list[dict]:
        """Return safe registry metadata without embedding arrays or file paths."""

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT t.payload, t.updated_at, COUNT(s.sample_id) AS sample_count,
                       MIN(s.sample_id) AS thumbnail_sample_id
                FROM templates AS t
                LEFT JOIN face_samples AS s ON s.subject_id = t.subject_id
                GROUP BY t.subject_id
                ORDER BY t.subject_id
                """
            ).fetchall()
        return [self._template_metadata(row) for row in rows]

    # Registry-oriented alias for the future API slice.
    list_template_records = list_template_metadata

    def get_template_metadata(self, subject_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT t.payload, t.updated_at, COUNT(s.sample_id) AS sample_count,
                       MIN(s.sample_id) AS thumbnail_sample_id
                FROM templates AS t
                LEFT JOIN face_samples AS s ON s.subject_id = t.subject_id
                WHERE t.subject_id = ?
                GROUP BY t.subject_id
                """,
                (subject_id,),
            ).fetchone()
        return None if row is None else self._template_metadata(row)

    def get_template_record(self, subject_id: str) -> dict | None:
        record = self.get_template_metadata(subject_id)
        if record is None:
            return None
        return {**record, "samples": self.list_face_samples(subject_id)}

    def list_face_samples(self, subject_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT sample_id, subject_id, vector_index, pose, quality_score,
                       source_filename, captured_at_ms, created_at
                FROM face_samples
                WHERE subject_id = ?
                ORDER BY vector_index, sample_id
                """,
                (subject_id,),
            ).fetchall()
        return [self._sample_metadata(row) for row in rows]

    def face_samples(self, subject_id: str) -> list[dict]:
        """Return stable, API-facing sample metadata using snake_case keys."""

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT sample_id, subject_id, vector_index, pose, quality_score,
                       source_filename, captured_at_ms, created_at
                FROM face_samples
                WHERE subject_id = ?
                ORDER BY vector_index, sample_id
                """,
                (subject_id,),
            ).fetchall()
        return [
            {
                "sample_id": str(row["sample_id"]),
                "subject_id": str(row["subject_id"]),
                "vector_index": int(row["vector_index"]),
                "pose": str(row["pose"]),
                "quality_score": float(row["quality_score"]),
                "source_filename": str(row["source_filename"]),
                "captured_at_ms": int(row["captured_at_ms"]),
                "created_at": str(row["created_at"]),
                "variants": ["crop", "aligned"],
            }
            for row in rows
        ]

    def get_face_sample(self, sample_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT sample_id, subject_id, vector_index, pose, quality_score,
                       source_filename, captured_at_ms, created_at
                FROM face_samples
                WHERE sample_id = ?
                """,
                (sample_id,),
            ).fetchone()
        return None if row is None else self._sample_metadata(row)

    def resolve_face_sample_path(
        self, sample_id: str, variant: Literal["crop", "aligned"]
    ) -> Path | None:
        """Resolve a retained image while enforcing the configured image root."""

        if variant not in ("crop", "aligned"):
            raise ValueError("variant must be 'crop' or 'aligned'")
        column = "crop_path" if variant == "crop" else "aligned_path"
        with self._lock:
            row = self._conn.execute(
                f"SELECT {column} AS image_path FROM face_samples WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
        if row is None:
            return None
        path = self._resolve_relative_path(row["image_path"])
        return path if path.is_file() else None

    def face_sample_path(self, sample_id: str, variant: str) -> Path | None:
        if variant not in ("crop", "aligned"):
            raise ValueError("variant must be 'crop' or 'aligned'")
        return self.resolve_face_sample_path(sample_id, variant)

    def read_face_sample_image(
        self, sample_id: str, variant: Literal["crop", "aligned"]
    ) -> bytes | None:
        path = self.resolve_face_sample_path(sample_id, variant)
        return None if path is None else path.read_bytes()

    def reassign_subject(self, source_id: str, target_id: str) -> bool:
        """Move a template and its gallery to a new subject ID in one transaction."""

        if not source_id or not target_id:
            raise ValueError("source_id and target_id must not be empty")

        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                if self._conn.execute(
                    "SELECT 1 FROM templates WHERE subject_id = ?", (target_id,)
                ).fetchone():
                    self._conn.rollback()
                    raise ValueError(f"target subject already has a template: {target_id}")

                source = self._conn.execute(
                    """
                    SELECT model_name, embedding_dim, payload
                    FROM templates
                    WHERE subject_id = ?
                    """,
                    (source_id,),
                ).fetchone()
                if source is None:
                    self._conn.rollback()
                    return False

                payload = json.loads(source["payload"])
                payload["subjectId"] = target_id
                self._conn.execute(
                    """
                    INSERT INTO templates (
                        subject_id, model_name, embedding_dim, payload, updated_at
                    ) VALUES (?, ?, ?, ?, datetime('now'))
                    """,
                    (
                        target_id,
                        source["model_name"],
                        source["embedding_dim"],
                        json.dumps(payload),
                    ),
                )
                self._conn.execute(
                    "UPDATE face_samples SET subject_id = ? WHERE subject_id = ?",
                    (target_id, source_id),
                )
                self._conn.execute(
                    "DELETE FROM templates WHERE subject_id = ?", (source_id,)
                )
                self._conn.commit()
                return True
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

    def delete(self, subject_id: str) -> bool:
        with self._lock:
            rows = self._conn.execute(
                "SELECT crop_path, aligned_path FROM face_samples WHERE subject_id = ?",
                (subject_id,),
            ).fetchall()
            paths = [
                row[key] for row in rows for key in ("crop_path", "aligned_path")
            ]
            cur = self._conn.execute(
                "DELETE FROM templates WHERE subject_id = ?", (subject_id,)
            )
            self._conn.commit()
        if cur.rowcount > 0:
            self._delete_relative_files(paths)
            return True
        return False

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM templates").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            if self._temporary_images is not None:
                self._temporary_images.cleanup()
                self._temporary_images = None

    def _upsert_template(self, template: FaceTemplate, payload: str) -> None:
        self._conn.execute(
            """
            INSERT INTO templates (subject_id, model_name, embedding_dim, payload, updated_at)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(subject_id) DO UPDATE SET
                model_name=excluded.model_name,
                embedding_dim=excluded.embedding_dim,
                payload=excluded.payload,
                updated_at=excluded.updated_at
            """,
            (template.subject_id, template.model_name, template.embedding_dim, payload),
        )

    def _prepare_samples(self, subject_id: str, samples: list[FaceSampleWrite]) -> list[dict]:
        if not subject_id:
            raise ValueError("subject_id must not be empty")
        if any(not isinstance(sample, FaceSampleWrite) for sample in samples):
            raise TypeError("samples must contain FaceSampleWrite values")

        staging_dir = self._image_root / f".staging-{uuid.uuid4().hex}"
        prepared: list[dict] = []
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            for vector_index, sample in enumerate(samples):
                self._validate_sample(sample)
                sample_id = uuid.uuid4().hex
                relative_dir = Path(sample_id[:2])
                crop_path = relative_dir / f"{sample_id}_crop.jpg"
                aligned_path = relative_dir / f"{sample_id}_aligned.jpg"
                staged_crop = staging_dir / crop_path.name
                staged_aligned = staging_dir / aligned_path.name
                staged_crop.write_bytes(sample.crop_jpeg)
                staged_aligned.write_bytes(sample.aligned_jpeg)
                prepared.append(
                    {
                        "sample_id": sample_id,
                        "vector_index": vector_index,
                        "pose": sample.pose,
                        "quality_score": float(sample.quality_score),
                        "source_filename": Path(sample.source_filename).name,
                        "captured_at_ms": int(sample.captured_at_ms),
                        "crop_path": crop_path.as_posix(),
                        "aligned_path": aligned_path.as_posix(),
                        "staged_crop": staged_crop,
                        "staged_aligned": staged_aligned,
                        "staging_dir": staging_dir,
                    }
                )
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        return prepared

    @staticmethod
    def _validate_sample(sample: FaceSampleWrite) -> None:
        if not sample.pose:
            raise ValueError("sample pose must not be empty")
        if not 0.0 <= float(sample.quality_score) <= 1.0:
            raise ValueError("sample quality_score must be between 0 and 1")
        if sample.captured_at_ms < 0:
            raise ValueError("sample captured_at_ms must be >= 0")
        for label, image in (
            ("crop_jpeg", sample.crop_jpeg),
            ("aligned_jpeg", sample.aligned_jpeg),
        ):
            if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
                raise ValueError(f"{label} must contain a complete JPEG image")

    def _resolve_relative_path(self, relative_path: str | Path) -> Path:
        relative = Path(relative_path)
        if relative.is_absolute():
            raise ValueError("face sample path must be relative")
        root = self._image_root.resolve()
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError("face sample path escapes the image root") from exc
        return candidate

    def _delete_relative_files(self, relative_paths: list[str]) -> None:
        for relative_path in relative_paths:
            try:
                self._resolve_relative_path(relative_path).unlink(missing_ok=True)
            except (OSError, ValueError):
                # Cleanup is best effort after commit, and must never follow a
                # corrupted legacy path outside the managed root.
                continue

    @staticmethod
    def _template_metadata(row: sqlite3.Row) -> dict:
        payload = json.loads(row["payload"])
        vectors = payload.get("vectors", [])
        poses = list(dict.fromkeys(str(vector.get("angle", "")) for vector in vectors))
        qualities = [float(vector.get("qualityScore", 0.0)) for vector in vectors]
        sample_count = int(row["sample_count"])
        return {
            "subjectId": str(payload["subjectId"]),
            "modelName": str(payload["modelName"]),
            "embeddingDim": int(payload["embeddingDim"]),
            "vectorCount": len(vectors),
            "poses": poses,
            "averageQuality": sum(qualities) / len(qualities) if qualities else 0.0,
            "updatedAt": str(row["updated_at"]),
            "sampleCount": sample_count,
            "thumbnailSampleId": row["thumbnail_sample_id"],
            "hasRetainedImages": sample_count > 0,
        }

    @staticmethod
    def _sample_metadata(row: sqlite3.Row) -> dict:
        return {
            "sampleId": str(row["sample_id"]),
            "subjectId": str(row["subject_id"]),
            "vectorIndex": int(row["vector_index"]),
            "pose": str(row["pose"]),
            "qualityScore": float(row["quality_score"]),
            "sourceFilename": str(row["source_filename"]),
            "capturedAtMs": int(row["captured_at_ms"]),
            "createdAt": str(row["created_at"]),
            "variants": ["crop", "aligned"],
        }
