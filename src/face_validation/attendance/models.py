"""Attendance records for one trip.

Application-domain data: who has boarded and alighted the bus on the current
trip. Linked to a student by `student_id` (the same key used by the roster and
the face template store).

A flat dataclass of plain strings so it maps 1:1 to a C++ struct and a single
SQLite row. Timestamps are ISO-ish strings from SQLite `datetime('now')`; an
empty string means "not yet".
"""

from __future__ import annotations

from dataclasses import dataclass

# Attendance status of a student on the current trip. A flat enum-like set of
# strings, one value at a time, so it ports cleanly and reads clearly in the UI.
STATUS_EXPECTED = "expected"  # on the roster, not seen yet this trip
STATUS_BOARDED = "boarded"  # checked in, not yet checked out — currently on board
STATUS_COMPLETED = "completed"  # checked in and checked out — done, safe
STATUS_ALIGHTED_ONLY = "alighted_only"  # checked out without a check-in (anomaly)


@dataclass(frozen=True)
class AttendanceRecord:
    student_id: str
    boarded_at: str = ""
    alighted_at: str = ""

    def status(self) -> str:
        boarded = bool(self.boarded_at)
        alighted = bool(self.alighted_at)
        if boarded and alighted:
            return STATUS_COMPLETED
        if boarded:
            return STATUS_BOARDED
        if alighted:
            return STATUS_ALIGHTED_ONLY
        return STATUS_EXPECTED

    def to_dict(self) -> dict:
        return {
            "studentId": self.student_id,
            "boardedAt": self.boarded_at,
            "alightedAt": self.alighted_at,
            "status": self.status(),
        }
