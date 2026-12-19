"""Finished conversation turns, kept on this computer so they can be read again or deleted."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Turn:
    conversation: int
    said_at: str
    user: str
    reply: str


class HistoryStore:
    def __init__(self, path: Path):
        self._path = path

    def start(self) -> int:
        """Begin a conversation and return its number. Empty ones are not shown."""
        with closing(self._connect()) as db, db:
            return db.execute(
                "INSERT INTO conversations (started_at) VALUES (?)", (_now(),)
            ).lastrowid

    def add(self, conversation: int, user: str, reply: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO turns (conversation, said_at, user, reply) VALUES (?, ?, ?, ?)",
                (conversation, _now(), user, reply),
            )

    def turns(self, conversation: int | None = None) -> list[Turn]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT conversation, said_at, user, reply FROM turns "
                "WHERE ?1 IS NULL OR conversation = ?1 ORDER BY id",
                (conversation,),
            ).fetchall()
            return [Turn(*row) for row in rows]

    def delete(self, conversation: int | None = None) -> int:
        """Delete one conversation, or all of them. Returns the number of deleted turns."""
        with closing(self._connect()) as db, db:
            count = db.execute(
                "DELETE FROM turns WHERE ?1 IS NULL OR conversation = ?1", (conversation,)
            ).rowcount
            db.execute("DELETE FROM conversations WHERE ?1 IS NULL OR id = ?1", (conversation,))
            return count

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._path, timeout=2.0)
        db.execute("PRAGMA secure_delete = ON")  # overwrite deleted text in the file
        db.execute(
            "CREATE TABLE IF NOT EXISTS conversations "
            "(id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, "
            "conversation INTEGER NOT NULL, said_at TEXT NOT NULL, "
            "user TEXT NOT NULL, reply TEXT NOT NULL)"
        )
        return db


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
