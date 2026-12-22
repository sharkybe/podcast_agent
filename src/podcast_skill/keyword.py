"""Keyword search over the chunks of an index file, with SQLite FTS5 and its trigram tokenizer.

Vector search blurs names and rare words; keyword search finds them. The trigram tokenizer
matches any three letters in a row, so a Hebrew word is found inside a longer one (with a prefix
such as ה, ו, ב, ל, ש attached) without a Hebrew stemmer.

The keyword index is a separate file next to the vector index (`bge-m3.db` -> `bge-m3.db.fts`),
built from its chunks. It lives on disk, so it costs almost no RAM, and it calls no API. The
server builds it at startup when it is missing or out of date; `python -m podcast_skill.keyword
<index.db>` builds it ahead of time (the Render build does this).
"""
from __future__ import annotations

import re
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

SUFFIX = ".fts"
# Hebrew one-letter prefixes (ו, ה, ב, ל, מ, ש, כ): a query word with one also searches without it
PREFIXES = "והבלמשכ"
# Common words that match almost every chunk and only add noise
STOPWORDS = {
    "איך", "אני", "אבל", "הוא", "היא", "כדי", "שלי", "שלך", "שלו", "שלה", "אתה", "אתם", "מתי", "למה",
    "כמה", "האם", "היה", "הייתה", "להם", "אותו", "אותה", "יותר", "מאוד", "בגלל", "עוד", "רוצה", "צריך",
    "צריכה", "אפשר", "פרק", "פרקים", "בפרק", "הפודקאסט", "פודקאסט", "דיברו", "דיברת", "מדברים", "אומרים",
    "what", "how", "the", "and", "about", "episode", "does", "did", "they", "with", "for",
}


def keyword_file(db_file: Path) -> Path:
    return db_file.with_name(db_file.name + SUFFIX)


def _stamp(conn: sqlite3.Connection, schema: str = "main") -> str:
    count, last = conn.execute(f"SELECT count(*), coalesce(max(id), 0) FROM {schema}.chunks").fetchone()
    return f"{count}:{last}"


def _is_current(out: Path, stamp: str) -> bool:
    if not out.exists():
        return False
    try:
        conn = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
        try:
            return conn.execute("SELECT value FROM meta WHERE key = 'source'").fetchone() == (stamp,)
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def build_keyword_index(db_file: Path, out: Optional[Path] = None, force: bool = False) -> Path:
    """Write the keyword index for `db_file` (skipped when it is already current). Returns its path."""
    db_file = Path(db_file)
    out = Path(out) if out else keyword_file(db_file)
    source = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        stamp = _stamp(source)
    finally:
        source.close()
    if not force and _is_current(out, stamp):
        return out
    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(f"file:{tmp}", uri=True)   # uri=True so ATTACH takes a read-only URI
    try:
        conn.execute("ATTACH DATABASE ? AS src", (f"file:{db_file}?mode=ro",))
        # contentless: the text stays in the vector index file; rowid = chunk id
        conn.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE VIRTUAL TABLE chunks USING fts5(text, tokenize = 'trigram', content = '');
        """)
        conn.execute("INSERT INTO chunks (rowid, text) SELECT id, text FROM src.chunks")
        conn.execute("INSERT INTO meta VALUES ('source', ?)", (_stamp(conn, "src"),))
        conn.commit()
        conn.execute("DETACH DATABASE src")
        conn.execute("VACUUM")
    finally:
        conn.close()
    tmp.replace(out)
    return out


def query_terms(text: str) -> list[str]:
    """Words worth matching: three letters or more (the trigram minimum), not a stopword; a Hebrew
    word with a one-letter prefix also without it."""
    terms: list[str] = []
    for word in re.findall(r"\w+", text.lower()):
        if len(word) < 3 or word.isdigit() or word in STOPWORDS:
            continue
        terms.append(word)
        if len(word) >= 4 and word[0] in PREFIXES and "֐" <= word[1] <= "׿":
            terms.append(word[1:])
    return list(dict.fromkeys(terms))


class KeywordIndex:
    """Read-only keyword search over one keyword index file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        self._lock = threading.Lock()

    @classmethod
    def for_index(cls, db_file: Path) -> "KeywordIndex":
        """Open the keyword index of `db_file`, building it first when needed. When the index's
        folder is read-only, the keyword index goes to the system's temp folder."""
        try:
            path = build_keyword_index(db_file)
        except (OSError, sqlite3.OperationalError):
            import tempfile

            path = build_keyword_index(db_file, Path(tempfile.gettempdir()) / keyword_file(Path(db_file)).name)
        return cls(path)

    def search(self, text: str, k: int = 20, chunk_ids: Optional[Sequence[int]] = None) -> list[int]:
        """Chunk ids, best match first (BM25). `chunk_ids` limits the search to those chunks."""
        terms = query_terms(text)
        if not terms:
            return []
        match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        sql = "SELECT rowid FROM chunks WHERE chunks MATCH ?"
        params: list = [match]
        if chunk_ids is not None:
            ids = [int(i) for i in chunk_ids]
            if not ids:
                return []
            sql += f" AND rowid IN ({','.join('?' * len(ids))})"
            params += ids
        sql += " ORDER BY bm25(chunks) LIMIT ?"
        params.append(int(k))
        with self._lock:
            try:
                return [row[0] for row in self._conn.execute(sql, params)]
            except sqlite3.OperationalError:   # a query FTS5 cannot parse: no keyword hits
                return []

    def close(self) -> None:
        self._conn.close()


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of several rankings of ids: (id, score), best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda pair: -pair[1])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        built = build_keyword_index(Path(name))
        print(f"Keyword index: {built} ({built.stat().st_size // 1024} KB)")
