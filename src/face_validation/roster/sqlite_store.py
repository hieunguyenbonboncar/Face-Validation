"""SQLite-backed roster store for local deployment.

One row per student. Mirrors the locking and connection strategy of
`store.sqlite_store.SqliteTemplateStore`: a single connection with
`check_same_thread=False` guarded by an RLock so it can serve the API's worker
threads without interleaving transactions.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from face_validation.roster.base import RosterStore
from face_validation.roster.models import Student

_SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id   TEXT PRIMARY KEY,
    full_name    TEXT NOT NULL,
    class_name   TEXT NOT NULL DEFAULT '',
    pickup_point TEXT NOT NULL DEFAULT '',
    parent_name  TEXT NOT NULL DEFAULT '',
    parent_phone TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class SqliteRosterStore(RosterStore):
    def __init__(self, db_path: str | Path) -> None:
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def upsert(self, student: Student) -> Student:
        # created_at is preserved on update (COALESCE keeps the existing row's
        # value); updated_at always advances to now.
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO students (
                    student_id, full_name, class_name, pickup_point,
                    parent_name, parent_phone, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                ON CONFLICT(student_id) DO UPDATE SET
                    full_name=excluded.full_name,
                    class_name=excluded.class_name,
                    pickup_point=excluded.pickup_point,
                    parent_name=excluded.parent_name,
                    parent_phone=excluded.parent_phone,
                    updated_at=datetime('now')
                """,
                (
                    student.student_id,
                    student.full_name,
                    student.class_name,
                    student.pickup_point,
                    student.parent_name,
                    student.parent_phone,
                ),
            )
            self._conn.commit()
        stored = self.get(student.student_id)
        assert stored is not None  # just written
        return stored

    def get(self, student_id: str) -> Student | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM students WHERE student_id = ?", (student_id,)
            ).fetchone()
        return _row_to_student(row) if row is not None else None

    def all(self) -> list[Student]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM students ORDER BY full_name COLLATE NOCASE"
            ).fetchall()
        return [_row_to_student(r) for r in rows]

    def delete(self, student_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM students").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _row_to_student(row: sqlite3.Row) -> Student:
    return Student(
        student_id=row["student_id"],
        full_name=row["full_name"],
        class_name=row["class_name"],
        pickup_point=row["pickup_point"],
        parent_name=row["parent_name"],
        parent_phone=row["parent_phone"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
