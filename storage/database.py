import sqlite3
from datetime import datetime, date
from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path


@dataclass
class SessionRecord:
    id: Optional[int]
    session_date: date
    service_name: str
    start_time: datetime
    end_time: Optional[datetime]
    unique_count: int
    notes: str = ""


class AttendanceDatabase:
    def __init__(self, db_path: str = "attendance.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_date TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    unique_count INTEGER NOT NULL DEFAULT 0,
                    notes TEXT DEFAULT ''
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_session_date
                ON sessions(session_date)
            """)

    def start_session(self, service_name: str) -> int:
        now = datetime.now()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """INSERT INTO sessions
                   (session_date, service_name, start_time, unique_count)
                   VALUES (?, ?, ?, 0)""",
                (now.date().isoformat(), service_name, now.isoformat())
            )
            return cursor.lastrowid

    def update_count(self, session_id: int, count: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE sessions SET unique_count = ? WHERE id = ?",
                (count, session_id)
            )

    def end_session(self, session_id: int, final_count: int, notes: str = ""):
        now = datetime.now()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """UPDATE sessions
                   SET end_time = ?, unique_count = ?, notes = ?
                   WHERE id = ?""",
                (now.isoformat(), final_count, notes, session_id)
            )

    def get_sessions_by_date(self, target_date: date) -> List[SessionRecord]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM sessions WHERE session_date = ? ORDER BY start_time",
                (target_date.isoformat(),)
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_all_sessions(self) -> List[SessionRecord]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY session_date DESC, start_time DESC"
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row) -> SessionRecord:
        return SessionRecord(
            id=row["id"],
            session_date=date.fromisoformat(row["session_date"]),
            service_name=row["service_name"],
            start_time=datetime.fromisoformat(row["start_time"]),
            end_time=(
                datetime.fromisoformat(row["end_time"])
                if row["end_time"] else None
            ),
            unique_count=row["unique_count"],
            notes=row["notes"] or ""
        )
