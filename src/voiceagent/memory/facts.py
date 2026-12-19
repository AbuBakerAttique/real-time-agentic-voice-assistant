"""Long-term memory: short facts about the user that survive a restart.

SQLite is the source of truth. The search index (Qdrant) is built from it and can always be
rebuilt, so a fact that is deleted here is gone for good. `secure_delete` makes SQLite overwrite
the old text in the file instead of only marking the space as free.
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Fact:
    id: int
    text: str
    updated_at: str


class FactStore:
    def __init__(self, path: Path):
        self._path = path

    def add(self, text: str) -> Fact:
        """Save a fact. The same text again (ignoring upper and lower case) only renews it."""
        with closing(self._connect()) as db, db:
            row = db.execute(
                "INSERT INTO facts (text, updated_at) VALUES (?, ?) "
                "ON CONFLICT (text) DO UPDATE SET updated_at = excluded.updated_at "
                "RETURNING id, text, updated_at",
                (_tidy(text), _now()),
            ).fetchone()
            return Fact(*row)

    def change(self, fact_id: int, text: str) -> Fact | None:
        """Replace the text. None if there is no such fact. ValueError if the text exists twice."""
        with closing(self._connect()) as db, db:
            try:
                row = db.execute(
                    "UPDATE facts SET text = ?, updated_at = ? WHERE id = ? "
                    "RETURNING id, text, updated_at",
                    (_tidy(text), _now(), fact_id),
                ).fetchone()
            except sqlite3.IntegrityError:
                raise ValueError("This fact is already saved") from None
            return Fact(*row) if row else None

    def delete(self, fact_id: int) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM facts WHERE id = ?", (fact_id,)).rowcount == 1

    def get(self, fact_id: int) -> Fact | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, text, updated_at FROM facts WHERE id = ?", (fact_id,)
            ).fetchone()
            return Fact(*row) if row else None

    def all(self) -> list[Fact]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id, text, updated_at FROM facts ORDER BY id").fetchall()
            return [Fact(*row) for row in rows]

    def _connect(self) -> sqlite3.Connection:
        # A new connection per call, because tools run on their own threads.
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._path, timeout=2.0)
        db.execute("PRAGMA secure_delete = ON")
        db.execute(
            "CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "text TEXT NOT NULL UNIQUE COLLATE NOCASE, updated_at TEXT NOT NULL)"
        )
        return db


def _tidy(text: str) -> str:
    clean = "".join(char for char in " ".join(text.split()) if char.isprintable()).strip()
    if not clean:
        raise ValueError("The fact is empty")
    return clean


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
