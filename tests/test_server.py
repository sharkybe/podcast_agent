import datetime as dt
from zoneinfo import ZoneInfo

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from podcast_skill.ask import Asker  # noqa: E402
from podcast_skill.index import index_show  # noqa: E402
from podcast_skill.paths import ShowPaths  # noqa: E402
from podcast_skill.server.app import (  # noqa: E402
    create_app, embedder_for_index, find_data_dir, find_index_file, ip_key,
)
from podcast_skill.server.store import MemoryStore  # noqa: E402

from test_ask import FakeLLM  # noqa: E402
from test_index import FakeEmbedder, show, words  # noqa: E402,F401  (fixture)

TZ = ZoneInfo("Asia/Jerusalem")


class Clock:
    def __init__(self):
        self.now = dt.datetime(2026, 11, 26, 12, 0, tzinfo=TZ)

    def __call__(self):
        return self.now


@pytest.fixture
def setup(config, show):  # noqa: F811
    embedder = FakeEmbedder()
    index_show(config, show, embedder=embedder, count_tokens=words)
    config["server"] = {"questions_per_day": 3, "questions_per_ip_per_day": 5, "answers_per_day": 100}
    llm = FakeLLM()
    asker = Asker(config, show, embedder=embedder, llm=llm)
    store, clock = MemoryStore(), Clock()

    def make(**server):
        config["server"].update(server)
        return TestClient(create_app(config, asker=asker, store=store, now=clock))

    return make, llm, store, clock


def ask(client, question="what about food?", ip="1.2.3.4"):
    return client.post("/api/ask", json={"question": question}, headers={"X-Forwarded-For": ip})


def test_ask_returns_answer_references_and_sets_cookie(setup):
    make, llm, *_ = setup
    client = make()
    r = ask(client)
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "They talk about food [1]."
    assert data["references"][0]["episode_id"] == 1
    assert data["questions_left"] == 2 and data["conversation_id"]
    assert data["fallback"] is False
    assert "error" not in data
    assert "food food food" not in r.text          # never transcript text
    assert "pa_uid" in r.cookies


def test_daily_limit_per_user_and_reset_at_midnight_israel_time(setup):
    make, _, _, clock = setup
    client = make()
    for i in range(3):
        assert ask(client, f"question {i}").status_code == 200
    r = ask(client, "one more")
    assert r.status_code == 429 and r.json()["error"] == "daily_limit"
    assert client.get("/api/limits").json()["questions_left"] == 0
    clock.now = dt.datetime(2026, 11, 26, 22, 30, tzinfo=dt.timezone.utc)   # 00:30 in Israel
    assert ask(client, "next day").status_code == 200


def test_ip_cap_applies_across_cookies(setup):
    make, *_ = setup
    for n in range(5):
        client = make()   # a new browser (no cookie) each time, same IP
        assert ask(client, f"q{n}").status_code == 200
    assert ask(make(), "q-last").status_code == 429
    assert ask(make(), "q-other-ip", ip="5.6.7.8").status_code == 200


def say(client, question, conversation_id):
    return client.post("/api/ask", json={"question": question, "conversation_id": conversation_id}).json()


def test_conversation_continues_over_several_questions(setup):
    make, llm, *_ = setup
    client = make()
    first = ask(client).json()
    second = say(client, "and kids?", first["conversation_id"])
    third = say(client, "and at night?", first["conversation_id"])
    assert first["conversation_id"] == second["conversation_id"] == third["conversation_id"]
    assert [d["questions_left"] for d in (first, second, third)] == [2, 1, 0]   # every message counts
    prompt = llm.prompts[-1][1]
    assert prompt.index("Listener: what about food?") < prompt.index("Listener: and kids?") < prompt.index("and at night?")


def test_question_without_an_id_starts_a_new_conversation(setup):
    make, llm, *_ = setup
    client = make()
    first = ask(client).json()
    second = ask(client, "sleep?").json()
    assert first["conversation_id"] != second["conversation_id"]
    assert "Listener:" not in llm.prompts[-1][1]


def test_someone_elses_or_unknown_conversation_starts_a_new_one(setup):
    make, llm, *_ = setup
    first = ask(make()).json()
    for conv_id in (first["conversation_id"], "nope"):
        data = say(make(), "and kids?", conv_id)
        assert data["conversation_id"] not in (first["conversation_id"], "nope")
        assert "Listener:" not in llm.prompts[-1][1]


def test_llm_failure_does_not_count(setup):
    make, llm, *_ = setup
    client = make()
    llm.fail = {"answer"}
    data = ask(client).json()
    assert data["fallback"] is True and data["fallback_reason"] == "llm_unavailable"
    assert data["answer"] is None and data["references"]
    assert data["questions_left"] == 3
    # the conversation goes on after it, and keeps the topic
    llm.fail = set()
    again = say(client, "and kids?", data["conversation_id"])
    assert again["fallback"] is False and again["conversation_id"] == data["conversation_id"]
    assert "Listener: what about food?" in llm.prompts[-1][1]


def test_global_budget_gives_episode_list_without_calling_the_llm(setup):
    make, llm, *_ = setup
    client = make(answers_per_day=1)
    assert ask(client, "first").json()["fallback"] is False
    calls = len(llm.prompts)
    data = ask(client, "second").json()
    assert data["fallback"] is True and data["fallback_reason"] == "daily_budget"
    assert data["references"]
    assert len(llm.prompts) == calls                  # no Gemini call
    assert data["questions_left"] == 2               # and it didn't count


def test_gemini_call_budget_is_counted_per_call(setup):
    make, llm, store, clock = setup
    client = make(gemini_calls_per_day=3)
    assert ask(client, "first").json()["fallback"] is False      # expand + answer: 2 calls
    assert [step for step, _ in llm.prompts] == ["expand", "answer"]
    assert ask(client, "second").json()["fallback"] is False     # 1 call left: answer only
    assert [step for step, _ in llm.prompts][2:] == ["answer"]
    data = ask(client, "third").json()
    assert data["fallback"] is True and data["fallback_reason"] == "daily_budget"
    assert len(llm.prompts) == 3
    clock.now = clock.now.replace(day=27, hour=10)               # past midnight Pacific
    assert ask(client, "fourth").json()["fallback"] is False


def test_internal_fields_stay_off_the_api(setup):
    make, *_ = setup
    data = ask(make()).json()
    assert "llm_calls" not in data and "tools_used" not in data and "error" not in data


def test_repeated_question_is_a_new_search(setup):
    make, llm, *_ = setup
    client = make()
    ask(client, "What about FOOD?")
    calls = len(llm.prompts)
    data = ask(make(), "what about food").json()
    assert len(llm.prompts) > calls and "cached" not in data


def test_question_validation(setup):
    make, *_ = setup
    client = make()
    assert ask(client, "   ").json()["error"] == "empty_question"
    r = ask(client, "x" * 301)
    assert r.status_code == 400 and r.json()["error"] == "question_too_long"
    assert client.get("/api/limits").json()["questions_left"] == 3


def test_health_and_home(setup):
    make, *_ = setup
    client = make()
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200
    assert 'dir="rtl"' in page.text
    assert "{{" not in page.text                      # every placeholder filled in
    assert "const MAX = 300;" in page.text and "const PER_DAY = 3;" in page.text
    assert "3 of 3 episodes are searchable" in page.text


def test_home_escapes_the_show_title(config, show):  # noqa: F811
    embedder = FakeEmbedder()
    index_show(config, show, embedder=embedder, count_tokens=words)
    asker = Asker(config, show, embedder=embedder, llm=FakeLLM())
    app = create_app(config, asker=asker, store=MemoryStore(), show_title='<b>"x"</b>')
    page = TestClient(app).get("/").text
    assert "<b>" not in page and "&lt;b&gt;" in page


def test_ip_key():
    assert ip_key("2001:db8:1:2:aaaa::1", "s") == ip_key("2001:db8:1:2:bbbb::9", "s")
    assert ip_key("1.2.3.4", "s") != ip_key("1.2.3.5", "s")


def test_find_data_dir(config, tmp_path):
    show = tmp_path / "data" / "my-show"
    (show / "index").mkdir(parents=True)
    (show / "episodes.csv").write_text("id\n")

    # an explicit show folder is used as-is
    assert find_data_dir(config, str(show)) == show.resolve()
    # a folder of shows (the cloned data repo) descends into the single show inside it
    assert find_data_dir(config, str(tmp_path / "data")) == show.resolve()
    # a folder with no shows is returned as-is (find_index_file then raises the clear error)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert find_data_dir(config, str(empty)) == empty.resolve()
    with pytest.raises(FileNotFoundError, match="not found"):
        find_data_dir(config, str(tmp_path / "nope"))


def test_server_prefers_the_configured_models_index(config, show):  # noqa: F811
    import shutil
    import sqlite3

    index_show(config, show, embedder=FakeEmbedder(), count_tokens=words)
    old = show.index_file("fake-model")
    current = show.index_file("@cf/baai/bge-m3")
    shutil.copy(old, current)
    conn = sqlite3.connect(current)
    conn.execute("UPDATE meta SET value = '@cf/baai/bge-m3' WHERE key = 'model'")
    conn.commit()
    conn.close()
    data_dir = ShowPaths.at(show.root).root
    assert find_index_file(data_dir, None, "bge-m3.db") == current
    assert find_index_file(data_dir, None, "missing.db") in (old, current)   # falls back to the smallest
    assert embedder_for_index(config, current).model == "@cf/baai/bge-m3"


def test_server_refuses_an_index_from_another_provider(config, show):  # noqa: F811
    index_show(config, show, embedder=FakeEmbedder(), count_tokens=words)
    with pytest.raises(RuntimeError, match="--rebuild"):
        embedder_for_index(config, show.index_file("fake-model"))


def test_home_greets_as_the_host(setup):
    make, *_ = setup
    page = make(host_name='עינת "x" <b>').get("/").text
    assert "עינת &quot;x&quot; &lt;b&gt;" in page and "<b>" not in page


def test_home_without_a_host_name(config, show):  # noqa: F811
    embedder = FakeEmbedder()
    index_show(config, show, embedder=embedder, count_tokens=words)
    asker = Asker(config, show, embedder=embedder, llm=FakeLLM())
    page = TestClient(create_app(config, asker=asker, store=MemoryStore(), show_title="Show")).get("/").text
    assert "{{" not in page and 'id="host-line"></div>' in page


def test_home_links_the_podcast_only_over_http(setup):
    make, *_ = setup
    assert 'data-url="https://open.spotify.com/show/abc"' in make(podcast_url="https://open.spotify.com/show/abc").get("/").text
    assert 'data-url=""' in make(podcast_url="javascript:alert(1)").get("/").text


def test_feedback_is_saved_without_identifying_details(setup):
    make, _, store, _ = setup
    client = make(feedback_per_day=2)
    assert 'id="feedback-open"' in client.get("/").text
    r = client.post("/api/feedback", json={"text": "  great site  "}, headers={"X-Forwarded-For": "9.9.9.9"})
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert [text for _, text in store.list_feedback()] == ["great site"]
    assert client.post("/api/feedback", json={"text": " "}).json()["error"] == "empty_feedback"
    assert client.post("/api/feedback", json={"text": "x" * 2001}).json()["error"] == "feedback_too_long"
    client.post("/api/feedback", json={"text": "two"}, headers={"X-Forwarded-For": "9.9.9.9"})
    r = client.post("/api/feedback", json={"text": "three"}, headers={"X-Forwarded-For": "9.9.9.9"})
    assert r.status_code == 429 and len(store.list_feedback()) == 2


def test_failed_save_does_not_count(setup):
    make, _, store, _ = setup
    client = make(feedback_per_day=1)
    real = store.add_feedback
    store.add_feedback = lambda text: (_ for _ in ()).throw(RuntimeError("db down"))
    assert client.post("/api/feedback", json={"text": "hi"}).status_code == 503
    store.add_feedback = real
    assert client.post("/api/feedback", json={"text": "hi"}).status_code == 200   # the failure gave it back


def test_admin_feedback_page_needs_the_password(setup, monkeypatch):
    make, _, store, _ = setup
    client = make()
    assert client.get("/admin/feedback").status_code == 404          # off without a password
    monkeypatch.setenv("FEEDBACK_ADMIN_PASSWORD", "pw")
    store.add_feedback('<script>"x"</script>')
    store.add_feedback("שלום")
    assert client.get("/admin/feedback").status_code == 401
    assert client.get("/admin/feedback", auth=("me", "wrong")).status_code == 401
    page = client.get("/admin/feedback", auth=("anyone", "pw"))
    assert page.status_code == 200 and "<script>" not in page.text and "&lt;script&gt;" in page.text
    assert page.text.index("שלום") < page.text.index("&lt;script&gt;")   # newest first
    csv_text = client.get("/admin/feedback?format=csv", auth=("anyone", "pw")).text
    assert csv_text.startswith("\ufefftime,feedback") and "שלום" in csv_text
