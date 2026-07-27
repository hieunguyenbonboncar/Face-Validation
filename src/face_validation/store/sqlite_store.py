"""SQLite-backed template store for local deployment.

One row per subject; the multi-vector template is stored as the JSON produced by
`FaceTemplate.to_dict()`. This keeps the schema trivial and makes the stored
form identical to what the API returns, so there is exactly one serialization to
reason about.

Embeddings live inside the JSON blob rather than a numeric column because SQLite
has no vector type and matching loads full templates anyway (see base.py). If
recognition later needs a real ANN index, that is a new backend, not a schema
migration here.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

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
"""


class SqliteTemplateStore(TemplateStore):
    def __init__(self, db_path: str | Path) -> None:
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False lets one store serve the API's worker threads.
        # That flag only *permits* cross-thread use; it does NOT coordinate it,
        # so a lock serializes every access — two concurrent upserts on one
        # connection would otherwise interleave transaction state and error out.
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def upsert(self, template: FaceTemplate) -> None:
        payload = json.dumps(template.to_dict())
        with self._lock:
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
            self._conn.commit()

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
        return [FaceTemplate.from_dict(json.loads(r["payload"])) for r in rows]

    def delete(self, subject_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM templates WHERE subject_id = ?", (subject_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM templates").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
