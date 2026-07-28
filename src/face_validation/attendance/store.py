"""SQLite-backed attendance store for the current trip.

One row per student who has been seen this trip. `mark_boarded` / `mark_alighted`
are idempotent: the first sighting stamps the time, later sightings of the same
student in the same phase are no-ops (a passenger lingering in front of the
camera must not keep "re-boarding"). `reset` clears the board for a new trip.

Single-trip by design (one bus, one active trip in the demo). A `trip_id` column
can be added later without changing callers, exactly as the other stores note.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from face_validation.attendance.models import AttendanceRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS attendance (
    student_id  TEXT PRIMARY KEY,
    boarded_at  TEXT NOT NULL DEFAULT '',
    alighted_at TEXT NOT NULL DEFAULT ''
);
"""


class SqliteAttendanceStore:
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

    def mark_boarded(self, student_id: str) -> tuple[AttendanceRecord, bool]:
        """Stamp the board time if not already set. Returns (record, newly_marked)."""
        return self._mark(student_id, "boarded_at")

    def mark_alighted(self, student_id: str) -> tuple[AttendanceRecord, bool]:
        """Stamp the alight time if not already set. Returns (record, newly_marked)."""
        return self._mark(student_id, "alighted_at")

    def _mark(self, student_id: str, column: str) -> tuple[AttendanceRecord, bool]:
        if not student_id:
            raise ValueError("student_id must not be empty")
        with self._lock:
            # Insert the row if new, then set the timestamp only when still blank.
            # The UPDATE's WHERE clause makes the stamp idempotent in one round trip.
            self._conn.execute(
                "INSERT OR IGNORE INTO attendance (student_id) VALUES (?)", (student_id,)
            )
            cur = self._conn.execute(
                f"UPDATE attendance SET {column} = datetime('now') "
                f"WHERE student_id = ? AND {column} = ''",
                (student_id,),
            )
            self._conn.commit()
            newly = cur.rowcount > 0
        record = self.get(student_id)
        assert record is not None  # just inserted
        return record, newly

    def get(self, student_id: str) -> AttendanceRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM attendance WHERE student_id = ?", (student_id,)
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def all(self) -> list[AttendanceRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM attendance").fetchall()
        return [_row_to_record(r) for r in rows]

    def reset(self) -> None:
        """Clear the whole board for a fresh trip."""
        with self._lock:
            self._conn.execute("DELETE FROM attendance")
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SqliteAttendanceStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _row_to_record(row: sqlite3.Row) -> AttendanceRecord:
    return AttendanceRecord(
        student_id=row["student_id"],
        boarded_at=row["boarded_at"],
        alighted_at=row["alighted_at"],
    )
