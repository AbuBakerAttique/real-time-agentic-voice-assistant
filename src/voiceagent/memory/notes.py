"""Notes the user asked to keep, in a local SQLite file."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path


class NoteStore:
    def __init__(self, path: Path):
        self._path = path

    def add(self, text: str) -> int:
        """Save a note and return its number."""
        # A new connection per call: tools run on their own threads, and a SQLite connection
        # belongs to the thread that opened it. `with db` commits, or undoes it all on an error.
        with closing(self._connect()) as db, db:
            # "?" passes the text as data, so a note can never become an SQL command.
            cursor = db.execute(
                "INSERT INTO notes (text, created_at) VALUES (?, ?)",
                (text, datetime.now(UTC).isoformat(timespec="seconds")),
            )
            return cursor.lastrowid

    def all(self) -> list[tuple[int, str]]:
        with closing(self._connect()) as db:
            return db.execute("SELECT id, text FROM notes ORDER BY id").fetchall()

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._path, timeout=2.0)
        db.execute(
            "CREATE TABLE IF NOT EXISTS notes "
            "(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        return db
