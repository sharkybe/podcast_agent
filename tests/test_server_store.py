"""The counter store, against memory and (when TEST_DATABASE_URL is set) a real Postgres."""
import datetime as dt
import os
import threading

import pytest

from podcast_skill.server.store import MemoryStore

DAY = dt.date(2026, 11, 26)


def _stores():
    yield pytest.param(MemoryStore, id="memory")
    url = os.environ.get("TEST_DATABASE_URL")
    yield pytest.param(url, id="postgres", marks=pytest.mark.skipif(not url, reason="TEST_DATABASE_URL not set"))


@pytest.fixture(params=list(_stores()))
def store(request):
    if request.param is MemoryStore:
        return MemoryStore()
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(request.param, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS usage, conversations, turns, answer_cache, feedback")
    from podcast_skill.server.store import PostgresStore

    return PostgresStore(request.param)


def test_take_is_all_or_nothing(store):
    both = [("user", "u", 2), ("ip", "i", 1)]
    assert store.take(DAY, both)
    assert not store.take(DAY, both)            # ip is full, so user is not increased either
    assert store.count(DAY, "user", "u") == 1
    store.give_back(DAY, both)
    assert store.count(DAY, "ip", "i") == 0
    assert store.take(DAY, [("global", "answers", None)])   # no limit


def test_take_under_concurrency_never_exceeds_the_limit(store):
    results = []
    threads = [threading.Thread(target=lambda: results.append(store.take(DAY, [("user", "u", 3)]))) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 3
    assert store.count(DAY, "user", "u") == 3


def test_turns_are_kept_in_order_per_conversation_and_user(store):
    for i in range(4):
        store.add_turn("c1", "u", f"q{i}", f"a{i}", DAY)
    store.add_turn("c2", "u", "other", "a", DAY)
    assert store.get_turns("c1", "u", 10) == [(f"q{i}", f"a{i}") for i in range(4)]
    assert store.get_turns("c1", "u", 2) == [("q2", "a2"), ("q3", "a3")]
    assert store.get_turns("c1", "u", 0) == []
    assert store.get_turns("c1", "someone-else", 10) == []


def test_cleanup(store):
    store.take(DAY, [("user", "u", 5)])
    store.add_turn("old", "u", "q", "a", DAY)
    store.cleanup(DAY + dt.timedelta(days=1))
    assert store.count(DAY, "user", "u") == 0
    assert store.get_turns("old", "u", 10) == []


def test_feedback_is_kept_newest_first(store):
    store.add_feedback("first")
    store.add_feedback("שני")
    store.cleanup(DAY + dt.timedelta(days=365))
    assert [text for _, text in store.list_feedback()] == ["שני", "first"]
