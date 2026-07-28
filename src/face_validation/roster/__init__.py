"""Student roster: descriptive metadata for enrolled students.

Separate from the biometric template store (`store/`); linked only by
`student_id`.
"""

from __future__ import annotations

from pathlib import Path

from face_validation.config import PROJECT_ROOT
from face_validation.roster.base import RosterStore
from face_validation.roster.models import Student
from face_validation.roster.sqlite_store import SqliteRosterStore

__all__ = ["Student", "RosterStore", "SqliteRosterStore", "open_roster"]


def open_roster(cfg) -> RosterStore:
    """Build the configured roster store from an AppConfig (or a bare RosterConfig).

    The `memory` backend maps to an in-process SQLite database so tests and
    production share one code path — only the file location differs. Mirrors
    `store.open_store`.
    """
    roster_cfg = getattr(cfg, "roster", cfg)
    if roster_cfg.backend == "memory":
        return SqliteRosterStore(":memory:")

    path = Path(roster_cfg.path)
    if not path.is_absolute():
        resolver = getattr(cfg, "resolve_path", None)
        path = resolver(roster_cfg.path) if resolver else PROJECT_ROOT / path
    return SqliteRosterStore(path)
