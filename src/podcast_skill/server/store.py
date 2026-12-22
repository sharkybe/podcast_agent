"""Counters, conversations and anonymous feedback for the hosted service.

Two implementations with the same methods:

- `PostgresStore`: used when `DATABASE_URL` is set (Render's free Postgres). It creates its own
  tables on startup, because a free Render database expires after 30 days and gets recreated.
- `MemoryStore`: for local runs and tests. Everything is lost on restart.

Counters are per day (the caller passes the day, in Israel time). A counter is only increased
if it stays within its limit, and several counters are increased together or not at all, so
two requests at the same moment cannot both take the last question.
"""
from __future__ import annotations

import datetime as dt
import threading
from typing import Optional, Protocol, Sequence


# (kind, key, limit): kind is "user", "ip" or "global"; limit None = count without a cap
Counter = tuple[str, str, Optional[int]]


class Store(Protocol):
    def take(self, day: dt.date, counters: Sequence[Counter]) -> bool:
        """Add 1 to every counter if none would go over its limit; otherwise change nothing."""
        ...

    def give_back(self, day: dt.date, counters: Sequence[Counter]) -> None:
        """Undo a `take` (the answer failed, so the question doesn't count)."""
        ...

    def count(self, day: dt.date, kind: str, key: str) -> int: ...

    def add_turn(self, conv_id: str, user: str, question: str, answer: str, day: dt.date) -> None:
        """Add a question and its answer to the end of a conversation (the first one starts it)."""
        ...

    def get_turns(self, conv_id: str, user: str, limit: int) -> list[tuple[str, str]]:
        """The last `limit` (question, answer) pairs, oldest first; none if it isn't this user's."""
        ...

    def add_feedback(self, text: str) -> None:
        """Keep one anonymous feedback message (only the text and the time). Never cleaned up."""
        ...

    def list_feedback(self) -> list[tuple[dt.datetime, str]]:
        """All feedback, newest first."""
        ...

    def cleanup(self, before: dt.date) -> None:
        """Drop counters and conversation turns older than `before`."""
        ...


class MemoryStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[tuple[dt.date, str, str], int] = {}
        self._turns: list[tuple[str, str, str, str, dt.date]] = []   # conversation, user, question, answer, day
        self._feedback: list[tuple[dt.datetime, str]] = []

    def take(self, day, counters):
        with self._lock:
            for kind, key, limit in counters:
                if limit is not None and self._counts.get((day, kind, key), 0) >= limit:
                    return False
            for kind, key, _ in counters:
                self._counts[(day, kind, key)] = self._counts.get((day, kind, key), 0) + 1
            return True

    def give_back(self, day, counters):
        with self._lock:
            for kind, key, _ in counters:
                if self._counts.get((day, kind, key), 0) > 0:
                    self._counts[(day, kind, key)] -= 1

    def count(self, day, kind, key):
        return self._counts.get((day, kind, key), 0)

    def add_turn(self, conv_id, user, question, answer, day):
        with self._lock:
            self._turns.append((conv_id, user, question, answer, day))

    def get_turns(self, conv_id, user, limit):
        with self._lock:
            mine = [(t[2], t[3]) for t in self._turns if t[0] == conv_id and t[1] == user]
        return mine[-limit:] if limit > 0 else []

    def add_feedback(self, text):
        with self._lock:
            self._feedback.append((dt.datetime.now(dt.timezone.utc), text))

    def list_feedback(self):
        return list(reversed(self._feedback))

    def cleanup(self, before):
        with self._lock:
            self._counts = {k: v for k, v in self._counts.items() if k[0] >= before}
            self._turns = [t for t in self._turns if t[4] >= before]


SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    day date NOT NULL,
    kind text NOT NULL,
    key text NOT NULL,
    count integer NOT NULL DEFAULT 0,
    PRIMARY KEY (day, kind, key)
);
CREATE TABLE IF NOT EXISTS turns (
    id bigserial PRIMARY KEY,
    conversation_id text NOT NULL,
    user_id text NOT NULL,
    day date NOT NULL,
    question text NOT NULL,
    answer text NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_conversation ON turns (conversation_id, id);
-- held one question and answer per row, for the single follow-up there used to be; replaced by turns
DROP TABLE IF EXISTS conversations;
-- answers used to be cached here; removed, along with every question and answer it held
DROP TABLE IF EXISTS answer_cache;
CREATE TABLE IF NOT EXISTS feedback (
    id bigserial PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    text text NOT NULL
);
"""


class PostgresStore:
    """One short connection per call: traffic is tiny, and it survives database restarts."""

    def __init__(self, url: str):
        import psycopg

        self._psycopg = psycopg
        self.url = url
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self):
        return self._psycopg.connect(self.url, autocommit=False)

    def take(self, day, counters):
        with self._connect() as conn:
            for kind, key, limit in counters:
                conn.execute(
                    "INSERT INTO usage (day, kind, key, count) VALUES (%s, %s, %s, 0) ON CONFLICT DO NOTHING",
                    (day, kind, key),
                )
                row = conn.execute(
                    "UPDATE usage SET count = count + 1 WHERE day = %s AND kind = %s AND key = %s"
                    " AND (%s::int IS NULL OR count < %s::int) RETURNING count",
                    (day, kind, key, limit, limit),
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return False
            conn.commit()
            return True

    def give_back(self, day, counters):
        with self._connect() as conn:
            for kind, key, _ in counters:
                conn.execute(
                    "UPDATE usage SET count = count - 1 WHERE day = %s AND kind = %s AND key = %s AND count > 0",
                    (day, kind, key),
                )

    def count(self, day, kind, key):
        with self._connect() as conn:
            row = conn.execute("SELECT count FROM usage WHERE day = %s AND kind = %s AND key = %s",
                               (day, kind, key)).fetchone()
        return int(row[0]) if row else 0

    def add_turn(self, conv_id, user, question, answer, day):
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO turns (conversation_id, user_id, day, question, answer) VALUES (%s,%s,%s,%s,%s)",
                (conv_id, user, day, question, answer),
            )

    def get_turns(self, conv_id, user, limit):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT question, answer FROM turns WHERE conversation_id = %s AND user_id = %s"
                " ORDER BY id DESC LIMIT %s", (conv_id, user, max(0, limit)),
            ).fetchall()
        return [(row[0], row[1]) for row in reversed(rows)]

    def add_feedback(self, text):
        with self._connect() as conn:
            conn.execute("INSERT INTO feedback (text) VALUES (%s)", (text,))

    def list_feedback(self):
        with self._connect() as conn:
            rows = conn.execute("SELECT created_at, text FROM feedback ORDER BY id DESC").fetchall()
        return [(row[0], row[1]) for row in rows]

    def cleanup(self, before):
        with self._connect() as conn:
            conn.execute("DELETE FROM usage WHERE day < %s", (before,))
            conn.execute("DELETE FROM turns WHERE day < %s", (before,))


def build_store(database_url: Optional[str]) -> Store:
    if database_url:
        # Render shows the URL as postgres://; psycopg accepts both spellings
        return PostgresStore(database_url)
    return MemoryStore()
