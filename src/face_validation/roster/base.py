"""Roster store abstraction.

A roster store persists one `Student` per `student_id` and lists them. SQLite is
the local backend; a server DB can be added later behind this same interface
without touching callers, exactly as the template store does.

Kept separate from `store.TemplateStore` on purpose: one holds biometric vectors,
the other holds descriptive metadata. They share only the `student_id` key.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

from face_validation.roster.models import Student


class RosterStore(ABC):
    @abstractmethod
    def upsert(self, student: Student) -> Student:
        """Insert or replace the student, returning the stored record with
        `created_at` / `updated_at` filled in by the store."""

    @abstractmethod
    def get(self, student_id: str) -> Student | None: ...

    @abstractmethod
    def all(self) -> list[Student]:
        """Return every student, ordered by name for stable UI listing."""

    @abstractmethod
    def delete(self, student_id: str) -> bool:
        """Remove a student. Returns True if one was removed."""

    @abstractmethod
    def count(self) -> int: ...

    def close(self) -> None:  # noqa: B027 - intentional no-op default; not all stores hold resources
        """Release resources. Safe to call more than once; no-op by default."""

    def __enter__(self) -> RosterStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
