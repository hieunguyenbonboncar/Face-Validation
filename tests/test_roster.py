"""Tests for the SQLite roster store and its config wiring."""

from __future__ import annotations

import pytest

from face_validation.config import RosterConfig, load_config
from face_validation.roster import SqliteRosterStore, Student, open_roster


def make_student(student_id: str, name: str = "Nguyen An") -> Student:
    return Student(
        student_id=student_id,
        full_name=name,
        class_name="3A",
        pickup_point="12 Nguyen Hue",
        parent_name="Chi Lan",
        parent_phone="0903000000",
    )


@pytest.fixture
def store():
    s = SqliteRosterStore(":memory:")
    yield s
    s.close()


class TestModel:
    def test_blank_id_rejected(self):
        with pytest.raises(ValueError):
            Student(student_id="  ", full_name="An")

    def test_blank_name_rejected(self):
        with pytest.raises(ValueError):
            Student(student_id="s1", full_name="   ")

    def test_round_trip_dict(self):
        s = make_student("s1")
        back = Student.from_dict(s.to_dict())
        assert back.student_id == "s1"
        assert back.full_name == s.full_name
        assert back.pickup_point == s.pickup_point

    def test_enrolled_flag_only_when_given(self):
        s = make_student("s1")
        assert "enrolled" not in s.to_dict()
        assert s.to_dict(enrolled=True)["enrolled"] is True


class TestCrud:
    def test_upsert_fills_timestamps(self, store):
        stored = store.upsert(make_student("s1"))
        assert stored.created_at
        assert stored.updated_at

    def test_get_missing_returns_none(self, store):
        assert store.get("nobody") is None

    def test_upsert_replaces_not_duplicates(self, store):
        store.upsert(make_student("s1", "An"))
        store.upsert(make_student("s1", "An Updated"))
        assert store.count() == 1
        assert store.get("s1").full_name == "An Updated"

    def test_upsert_preserves_created_at(self, store):
        first = store.upsert(make_student("s1", "An"))
        second = store.upsert(make_student("s1", "An Updated"))
        assert second.created_at == first.created_at

    def test_all_ordered_by_name(self, store):
        store.upsert(make_student("s1", "Zebra"))
        store.upsert(make_student("s2", "Alpha"))
        names = [s.full_name for s in store.all()]
        assert names == ["Alpha", "Zebra"]

    def test_delete(self, store):
        store.upsert(make_student("s1"))
        assert store.delete("s1") is True
        assert store.delete("s1") is False
        assert store.count() == 0


class TestPersistence:
    def test_survives_reopen(self, tmp_path):
        db = tmp_path / "roster.db"
        with SqliteRosterStore(db) as s:
            s.upsert(make_student("s1"))
        with SqliteRosterStore(db) as s2:
            assert s2.get("s1") is not None

    def test_creates_parent_dir(self, tmp_path):
        db = tmp_path / "nested" / "dir" / "roster.db"
        with SqliteRosterStore(db) as s:
            s.upsert(make_student("s1"))
            assert s.count() == 1


class TestOpenRoster:
    def test_memory_backend_from_bare_config(self):
        with open_roster(RosterConfig(backend="memory")) as store:
            assert store.count() == 0

    def test_sqlite_backend_from_bare_config(self, tmp_path):
        db = tmp_path / "roster.db"
        with open_roster(RosterConfig(backend="sqlite", path=str(db))) as store:
            store.upsert(make_student("s1"))
        assert db.is_file()

    def test_app_config_carries_roster(self):
        cfg = load_config()
        assert cfg.roster.backend == "sqlite"
