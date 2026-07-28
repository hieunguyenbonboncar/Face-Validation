"""Attendance for the current trip: who has boarded and alighted.

Separate from the roster (who rides the bus) and the template store (their
faces); linked by `student_id`.
"""

from __future__ import annotations

from pathlib import Path

from face_validation.attendance.models import (
    STATUS_ALIGHTED_ONLY,
    STATUS_BOARDED,
    STATUS_COMPLETED,
    STATUS_EXPECTED,
    AttendanceRecord,
)
from face_validation.attendance.store import SqliteAttendanceStore
from face_validation.config import PROJECT_ROOT

__all__ = [
    "AttendanceRecord",
    "SqliteAttendanceStore",
    "open_attendance",
    "STATUS_EXPECTED",
    "STATUS_BOARDED",
    "STATUS_COMPLETED",
    "STATUS_ALIGHTED_ONLY",
]


def open_attendance(cfg) -> SqliteAttendanceStore:
    """Build the configured attendance store from an AppConfig (or a bare
    AttendanceConfig). Mirrors `store.open_store` / `roster.open_roster`."""
    att_cfg = getattr(cfg, "attendance", cfg)
    if att_cfg.backend == "memory":
        return SqliteAttendanceStore(":memory:")

    path = Path(att_cfg.path)
    if not path.is_absolute():
        resolver = getattr(cfg, "resolve_path", None)
        path = resolver(att_cfg.path) if resolver else PROJECT_ROOT / path
    return SqliteAttendanceStore(path)
