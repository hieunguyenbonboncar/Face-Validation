"""Student roster records.

This is application-domain data (who rides the bus), deliberately separate from
the biometric `FaceTemplate` in `store/`. The link between them is `student_id`:
a student's face template is stored under the same id in the template store.

`Student` is a flat dataclass of plain strings so it maps cleanly to a C++
struct and to a single SQLite row. No nested objects, no Python-only types.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Student:
    """One student registered to ride the bus.

    `student_id` is the stable key shared with the face template store. The
    remaining fields are descriptive metadata shown in the UI; only the name is
    required, the rest may be empty strings when unknown.
    """

    student_id: str
    full_name: str
    class_name: str = ""
    pickup_point: str = ""
    parent_name: str = ""
    parent_phone: str = ""
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.student_id.strip():
            raise ValueError("student_id must not be empty")
        if not self.full_name.strip():
            raise ValueError("full_name must not be empty")

    def to_dict(self, *, enrolled: bool | None = None) -> dict:
        """Serialize for the API. `enrolled` is a join with the template store,
        not stored on the roster row itself, so it is passed in when known."""
        data = {
            "studentId": self.student_id,
            "fullName": self.full_name,
            "className": self.class_name,
            "pickupPoint": self.pickup_point,
            "parentName": self.parent_name,
            "parentPhone": self.parent_phone,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }
        if enrolled is not None:
            data["enrolled"] = enrolled
        return data

    @staticmethod
    def from_dict(data: dict) -> Student:
        return Student(
            student_id=str(data["studentId"]),
            full_name=str(data["fullName"]),
            class_name=str(data.get("className", "")),
            pickup_point=str(data.get("pickupPoint", "")),
            parent_name=str(data.get("parentName", "")),
            parent_phone=str(data.get("parentPhone", "")),
            created_at=str(data.get("createdAt", "")),
            updated_at=str(data.get("updatedAt", "")),
        )
