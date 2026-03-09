import tempfile
import os
from datetime import date, datetime
import pytest
from storage.database import AttendanceDatabase, SessionRecord


@pytest.fixture
def db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        yield AttendanceDatabase(path)
    finally:
        os.unlink(path)


def test_start_session(db):
    sid = db.start_session("9:00 AM Service")
    assert sid is not None
    sessions = db.get_all_sessions()
    assert len(sessions) == 1
    assert sessions[0].service_name == "9:00 AM Service"
    assert sessions[0].unique_count == 0
    assert sessions[0].end_time is None


def test_update_count(db):
    sid = db.start_session("Test")
    db.update_count(sid, 42)
    sessions = db.get_all_sessions()
    assert sessions[0].unique_count == 42


def test_end_session(db):
    sid = db.start_session("Test")
    db.update_count(sid, 10)
    db.end_session(sid, 10, "notes")
    sessions = db.get_all_sessions()
    assert sessions[0].end_time is not None
    assert sessions[0].unique_count == 10
    assert sessions[0].notes == "notes"


def test_get_sessions_by_date(db):
    db.start_session("Morning")
    db.start_session("Evening")
    today = date.today()
    by_date = db.get_sessions_by_date(today)
    assert len(by_date) == 2


def test_empty_database(db):
    assert db.get_all_sessions() == []
    assert db.get_sessions_by_date(date.today()) == []
