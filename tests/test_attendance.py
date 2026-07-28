"""Tests for the SQLite attendance store and its config wiring."""

from __future__ import annotations

import pytest

from face_validation.attendance import (
    STATUS_ALIGHTED_ONLY,
    STATUS_BOARDED,
    STATUS_COMPLETED,
    STATUS_EXPECTED,
    SqliteAttendanceStore,
    open_attendance,
)
from face_validation.attendance.models import AttendanceRecord
from face_validation.config import AttendanceConfig, load_config


@pytest.fixture
def store():
    s = SqliteAttendanceStore(":memory:")
    yield s
    s.close()


class TestStatus:
    def test_expected_when_empty(self):
        assert AttendanceRecord("s1").status() == STATUS_EXPECTED

    def test_boarded(self):
        assert AttendanceRecord("s1", boarded_at="t").status() == STATUS_BOARDED

    def test_completed(self):
        assert AttendanceRecord("s1", boarded_at="t", alighted_at="u").status() == STATUS_COMPLETED

    def test_alighted_only(self):
        assert AttendanceRecord("s1", alighted_at="u").status() == STATUS_ALIGHTED_ONLY


class TestMarking:
    def test_mark_boarded_is_new_then_idempotent(self, store):
        rec, newly = store.mark_boarded("s1")
        assert newly is True
        assert rec.boarded_at
        rec2, newly2 = store.mark_boarded("s1")
        assert newly2 is False
        assert rec2.boarded_at == rec.boarded_at  # time not overwritten

    def test_board_then_alight(self, store):
        store.mark_boarded("s1")
        rec, newly = store.mark_alighted("s1")
        assert newly is True
        assert rec.status() == STATUS_COMPLETED

    def test_alight_without_board_is_anomaly(self, store):
        rec, _ = store.mark_alighted("ghost")
        assert rec.status() == STATUS_ALIGHTED_ONLY

    def test_blank_id_rejected(self, store):
        with pytest.raises(ValueError):
            store.mark_boarded("")

    def test_reset_clears_board(self, store):
        store.mark_boarded("s1")
        store.mark_boarded("s2")
        assert store.count() == 2
        store.reset()
        assert store.count() == 0
        assert store.get("s1") is None

    def test_all_returns_records(self, store):
        store.mark_boarded("s1")
        store.mark_alighted("s2")
        ids = {r.student_id for r in store.all()}
        assert ids == {"s1", "s2"}


class TestPersistence:
    def test_survives_reopen(self, tmp_path):
        db = tmp_path / "att.db"
        with SqliteAttendanceStore(db) as s:
            s.mark_boarded("s1")
        with SqliteAttendanceStore(db) as s2:
            assert s2.get("s1") is not None


class TestOpenAttendance:
    def test_memory_backend(self):
        with open_attendance(AttendanceConfig(backend="memory")) as store:
            assert store.count() == 0

    def test_sqlite_backend(self, tmp_path):
        db = tmp_path / "att.db"
        with open_attendance(AttendanceConfig(backend="sqlite", path=str(db))) as store:
            store.mark_boarded("s1")
        assert db.is_file()

    def test_app_config_carries_attendance(self):
        cfg = load_config()
        assert cfg.attendance.backend == "sqlite"
