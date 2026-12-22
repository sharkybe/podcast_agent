import datetime as dt
import json

import pytest

from podcast_skill.agent import episode_from_conversation, renumber_passage_markers
from podcast_skill.ask import Asker, Turn
from podcast_skill.index import VectorIndex, index_show, stitch
from podcast_skill.keyword import KeywordIndex, build_keyword_index, keyword_file, query_terms, rrf
from podcast_skill.llm import LLMError, ModelReply, ToolCall, ToolResults
from podcast_skill.outline import build_outlines, outlines_path

from test_index import FakeEmbedder, show, words  # noqa: F401  (fixture)


class ScriptedLLM:
    """Plays back model turns: each item is a ModelReply, an exception, or a function of the
    history that returns one. Records every call."""

    model = "fake-llm"

    def __init__(self, *turns):
        self.turns = list(turns)
        self.calls = []

    def chat(self, system, history, tools, *, allow_tools=True, max_output_tokens=2048, thinking_budget=None):
        self.calls.append({"system": system, "history": list(history), "tools": [t.name for t in tools],
                           "allow_tools": allow_tools})
        turn = self.turns.pop(0)
        if callable(turn):
            turn = turn(history)
        if isinstance(turn, Exception):
            raise turn
        return turn

    def generate(self, system, prompt, **kwargs):
        raise AssertionError("agent mode should not call generate")


def answer(text):
    return ModelReply(text)


def tools(*calls):
    return ModelReply("", [ToolCall(name, args, f"c{i}") for i, (name, args) in enumerate(calls)])


@pytest.fixture
def agent_show(config, show):  # noqa: F811
    config["ask"] = {"mode": "agent", "first_passages": 2, "tool_passages": 2}
    embedder = FakeEmbedder()
    index_show(config, show, embedder=embedder, count_tokens=words)
    return config, show, embedder


def make(agent_show, llm):
    config, show, embedder = agent_show  # noqa: F811
    return Asker(config, show, embedder=embedder, llm=llm)


def first_prompt(llm):
    return llm.calls[0]["history"][0]


def tool_result(llm, call_index=1):
    results = [m for m in llm.calls[call_index]["history"] if isinstance(m, ToolResults)][-1]
    return results.results[0][1]


# ---------------------------------------------------------------- the loop


def test_answers_in_one_call_from_the_first_search(agent_show):
    llm = ScriptedLLM(answer("They talk about food [P1]."))
    result = make(agent_show, llm).ask("what about food?")
    assert not result.fallback
    assert result.answer == "They talk about food [1]."
    assert result.llm_calls == 1 and result.tools_used == []
    assert [r.episode_id for r in result.references] == [1]
    assert "[P1] Episode #1 \"Episode 1\"" in first_prompt(llm)
    assert llm.calls[0]["allow_tools"] is True
    # transcript text goes to the model only
    assert "food" not in json.dumps([r.title for r in result.references])


def test_search_tool_adds_new_passages_and_last_turn_has_no_tools(agent_show):
    llm = ScriptedLLM(
        tools(("search_transcripts", {"queries": ["school"]})),
        answer("Food [P1] and school [P2]."),
    )
    config, *_ = agent_show
    config["ask"].update(max_turns=2, first_passages=1)
    result = make(agent_show, llm).ask("food")
    assert result.llm_calls == 2 and result.tools_used == ["search_transcripts"]
    assert result.queries == ["school"]
    found = tool_result(llm)
    assert found.startswith("[P2] Episode #3")
    assert llm.calls[1]["allow_tools"] is False   # the last turn must answer
    assert [r.episode_id for r in result.references] == [1, 3]
    assert result.answer == "Food [1] and school [3]."


def test_search_skips_passages_already_shown_and_is_capped(agent_show):
    config, *_ = agent_show
    config["ask"]["max_searches"] = 1
    llm = ScriptedLLM(
        tools(("search_transcripts", {"queries": ["food"]}), ("search_transcripts", {"queries": ["sleep"]})),
        answer("ok"),
    )
    make(agent_show, llm).ask("food")
    results = [m for m in llm.calls[1]["history"] if isinstance(m, ToolResults)][0].results
    first_ids = {line.split("]")[0] for line in first_prompt(llm).splitlines() if line.startswith("[P")}
    for pid in first_ids:
        assert f"{pid}]" not in results[0][1]
    assert "No more searches" in results[1][1]


def test_search_inside_one_episode(agent_show):
    llm = ScriptedLLM(tools(("search_transcripts", {"queries": ["food"], "episode": 2})), answer("ok"))
    make(agent_show, llm).ask("school")
    found = tool_result(llm)
    assert "Episode #2" in found and "Episode #1" not in found and "Episode #3" not in found


def test_read_around_returns_the_neighbouring_chunks(agent_show):
    config, show, embedder = agent_show  # noqa: F811
    config["ask"]["neighbours"] = False
    config["ask"]["first_passages"] = 1
    llm = ScriptedLLM(tools(("read_around", {"passage": "P1", "before": 2, "after": 3})), answer("ok"))
    make(agent_show, llm).ask("food food food")
    first = first_prompt(llm)
    stretch = tool_result(llm)
    assert "[P1] Episode #1" in first and "food dinner" not in first
    assert stretch.startswith("[P2] Episode #1") and "(around P1)" in stretch
    assert stretch.endswith("food food food\nfood dinner\nsleep")


def test_unknown_passage_and_bad_arguments_are_told_to_the_model(agent_show):
    llm = ScriptedLLM(tools(("read_around", {"passage": "P99"}), ("read_section", {"episode": 1})), answer("ok"))
    make(agent_show, llm).ask("food")
    results = [m for m in llm.calls[1]["history"] if isinstance(m, ToolResults)][0].results
    assert "No passage P99" in results[0][1]
    assert "Bad arguments" in results[1][1]


def test_read_section_by_time(agent_show):
    llm = ScriptedLLM(tools(("read_section", {"episode": 2, "start": "0:10", "end": "0:40"})), answer("[P3]"))
    result = make(agent_show, llm).ask("food")
    section = tool_result(llm)
    assert section.startswith("[P3] Episode #2") and "night sleep" in section
    assert result.references[0].episode_id == 2


def test_find_episodes(agent_show):
    llm = ScriptedLLM(
        tools(("find_episodes", {"latest": 2}), ("find_episodes", {"title_words": "Episode 1"}),
              ("find_episodes", {"from_date": "2020-01-02", "to_date": "2020-01-02"}),
              ("find_episodes", {"number": 7})),
        answer("ok"),
    )
    make(agent_show, llm).ask("latest?")
    latest, title, dates, missing = [r for _, r in
                                     [m for m in llm.calls[1]["history"] if isinstance(m, ToolResults)][0].results]
    assert latest.splitlines() == ['#3 "Episode 3" (2020-01-03)', '#2 "Episode 2" (2020-01-02)']
    assert title.startswith('#1 "Episode 1"')
    assert dates == '#2 "Episode 2" (2020-01-02)'
    assert missing == "No episode matches."


def test_outline_tool_only_with_outlines(agent_show, show):  # noqa: F811
    llm = ScriptedLLM(answer("ok"))
    make(agent_show, llm).ask("food")
    assert "episode_outline" not in llm.calls[0]["tools"]
    outlines_path(show).write_text(json.dumps({"episodes": {"1": {
        "summary": "About food.", "sections": [{"start": "0:30", "title": "Dinner", "gist": "Dinner time."}]}}}),
        encoding="utf-8")
    llm = ScriptedLLM(tools(("episode_outline", {"episode": 1}), ("episode_outline", {"episode": 2})), answer("ok"))
    make(agent_show, llm).ask("food")
    assert "episode_outline" in llm.calls[0]["tools"]
    assert "episode_outline" in llm.calls[0]["system"]
    results = [m for m in llm.calls[1]["history"] if isinstance(m, ToolResults)][0].results
    assert "Summary: About food." in results[0][1] and "- [P3] 0:30 Dinner: Dinner time." in results[0][1]
    assert "No outline for episode #2" in results[1][1]


def test_one_call_left_means_no_tools(agent_show):
    llm = ScriptedLLM(answer("ok [P1]"))
    result = make(agent_show, llm).ask("food", max_llm_calls=1)
    assert llm.calls[0]["allow_tools"] is False
    assert "1 turns in all" in llm.calls[0]["system"]
    assert result.llm_calls == 1


def test_no_calls_left_gives_the_episode_list(agent_show):
    llm = ScriptedLLM()
    result = make(agent_show, llm).ask("food", max_llm_calls=0)
    assert result.fallback and llm.calls == []
    assert result.references[0].episode_id == 1


def test_model_failure_falls_back_to_the_episode_list(agent_show):
    llm = ScriptedLLM(tools(("search_transcripts", {"queries": ["sleep"]})), LLMError("Gemini error 429"))
    result = make(agent_show, llm).ask("food")
    assert result.fallback and "429" in result.error
    assert result.references[0].episode_id == 1
    assert result.tools_used == ["search_transcripts"]


def test_later_question_sends_the_conversation(agent_show):
    llm = ScriptedLLM(answer("ok"))
    make(agent_show, llm).ask("and at night?", [Turn("what about food?", "Food."), Turn("and sleep?", "Sleep.")])
    prompt = first_prompt(llm)
    assert prompt.startswith("The conversation so far:\n\nListener: what about food?\nYou: Food.\n\nListener: and sleep?")
    assert "search_transcripts" in prompt and prompt.endswith("Question: and at night?")


def test_later_question_keeps_the_topic_and_leaves_room_for_a_new_one(agent_show):
    config, show, embedder = agent_show
    calls, original = [], embedder.embed
    embedder.embed = lambda texts: calls.append(list(texts)) or original(texts)
    llm = ScriptedLLM(answer("ok"))
    # the topic so far is sleep, the new question is about food: each gets one of the 2 first passages
    make(agent_show, llm).ask("food", [Turn("sleep sleep sleep", "Sleep.")])
    passages = first_prompt(llm).split("Passages from a first search:")[1]
    assert "Episode #1 " in passages and "Episode #2 " in passages
    assert calls == [["food", "sleep sleep sleep food"]]     # one embedding request


def test_tool_turns_keep_the_model_reply_in_the_history(agent_show):
    first = tools(("find_episodes", {"latest": 1}))
    llm = ScriptedLLM(first, answer("ok"))
    make(agent_show, llm).ask("latest")
    history = llm.calls[1]["history"]
    assert history[1] is first and isinstance(history[2], ToolResults)


def test_persona_goes_into_the_agent_prompt(agent_show, tmp_path):
    style = tmp_path / "style.md"
    style.write_text("STYLE-GUIDE-TEXT", encoding="utf-8")
    config, *_ = agent_show
    config["ask"]["persona"] = [str(style)]
    llm = ScriptedLLM(answer("ok"))
    make(agent_show, llm).ask("food")
    assert "STYLE-GUIDE-TEXT" in llm.calls[0]["system"] and "[P3]" in llm.calls[0]["system"]


def test_renumber_passage_markers():
    text, order = renumber_passage_markers("A [P3]. B [P1, p3]. C [2] D [P9].", ["P1", "P2", "P3"])
    assert text == "A [1]. B [2, 1]. C [3] D."
    assert order == ["P3", "P1", "P2"]


def test_markers_with_a_hebrew_letter_still_count():
    text, order = renumber_passage_markers("A [פ3, P1]. B [פ1]. [פרק 3]", ["P1", "P2", "P3"])
    assert text == "A [1, 2]. B [2]. [פרק 3]"
    assert order == ["P3", "P1"]


def test_episode_from_conversation():
    history = [Turn("q", 'בפרק 10 וגם בפרק 24 דיברתי\n(Sources: episode #64 "x" at 2:11)'),
               Turn("q", 'כן.\n(Sources: episode #141 "y" at 1:00)')]
    known = {10, 24, 64, 141}

    def found(question):
        hit = episode_from_conversation(question, history, known)
        return hit and hit[0]

    assert found("ספרי לי עוד על הפרק הראשון שהזכרת") == 10
    assert found("ומה עם הפרק השני שהזכרת?") == 24
    assert found("הפרק האחרון שהזכרת") == 141
    assert found("מה עוד היה בפרק הזה?") == 141
    assert found("באיזה פרק דיברת על שינה?") is None
    assert found("על מה היה הפרק האחרון?") is None          # the show's latest, not the conversation's
    assert episode_from_conversation("הפרק הזה", [], known) is None


def test_that_episode_opens_its_own_passages(agent_show):
    llm = ScriptedLLM(answer("ok"))
    make(agent_show, llm).ask("ספרי עוד על הפרק הזה", [Turn("food?", "דיברתי על זה בפרק 3.")])
    assert "The question is about Episode #3 " in first_prompt(llm)


def test_tool_results_convert_to_gemini_messages():
    pytest.importorskip("google.genai")
    from podcast_skill.llm import gemini_contents

    part = gemini_contents([ToolResults([(ToolCall("read_around", {}, "c1"), "text")])])[0].parts[0]
    assert part.function_response.id == "c1" and part.function_response.response == {"result": "text"}


# ---------------------------------------------------------------- keyword search


def test_keyword_index_finds_words_and_hebrew_without_prefix(tmp_path):
    import sqlite3

    db = tmp_path / "x.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, episode_id INT, chunk_index INT, t_start INT, "
                 "t_end INT, text TEXT, embedding BLOB)")
    rows = [(1, "הילדים הולכים לישון מאוחר"), (2, "ארוחת ערב משפחתית"), (3, "גן ילדים ובית ספר")]
    conn.executemany("INSERT INTO chunks VALUES (?, 1, ?, 0, 0, ?, x'')", [(i, i, t) for i, t in rows])
    conn.commit()
    conn.close()
    path = build_keyword_index(db)
    assert path == keyword_file(db) and path.name == "x.db.fts"
    index = KeywordIndex(path)
    assert set(index.search("ילדים")) == {1, 3}
    assert index.search("בארוחת") == [2]          # the prefix ב is dropped too
    assert index.search("ילדים", chunk_ids=[3]) == [3]
    assert index.search("איך מה") == []           # only stopwords and short words
    assert index.search('"') == []
    mtime = path.stat().st_mtime_ns
    assert build_keyword_index(db).stat().st_mtime_ns == mtime   # current: not rebuilt


def test_query_terms():
    assert query_terms("איך מתמודדים עם הבכי של התינוק?") == ["מתמודדים", "תמודדים", "הבכי", "בכי", "התינוק", "תינוק"]


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 4]])
    assert fused[0][0] == 3


def test_keyword_search_runs_in_agent_mode(agent_show):
    llm = ScriptedLLM(answer("ok"))
    asker = make(agent_show, llm)
    assert asker.keyword is not None
    assert asker.keyword.search("school")


def test_stitch_drops_repeated_lines():
    assert stitch(["a\nb\nc", "b\nc\nd", "e"]) == "a\nb\nc\nd\ne"
    assert stitch(["a"]) == "a"


def test_vector_index_helpers(agent_show):
    config, show, embedder = agent_show  # noqa: F811
    index = VectorIndex(show.index_file(embedder.model))
    chunks = index.episode_chunks(1)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert index.hit(chunks[0].chunk_id, 0.5).score == 0.5
    assert index.hit(-1) is None
    assert index.searchable_episodes == {1, 2, 3}


# ---------------------------------------------------------------- outlines


class OutlineLLM:
    model = "fake-llm"

    def __init__(self, fail_on=()):
        self.prompts = []
        self.fail_on = set(fail_on)

    def generate(self, system, prompt, **kwargs):
        self.prompts.append(prompt)
        if len(self.prompts) in self.fail_on:
            raise LLMError("Gemini error 429: quota")
        return json.dumps({"summary": "S", "sections": [{"start": "0:00", "title": "T", "gist": "G"},
                                                        {"start": "bad", "title": "x"}]})


def test_build_outlines_is_incremental(show):  # noqa: F811
    llm = OutlineLLM()
    counts = build_outlines(show, llm, limit=2, sleep=lambda s: None)
    assert counts == {"written": 2, "failed": 0, "already": 1}
    data = json.loads(outlines_path(show).read_text(encoding="utf-8"))
    assert data["episodes"]["1"] == {"summary": "S", "sections": [{"start": "0:00", "title": "T", "gist": "G"}]}
    assert "[0:00] food food food" in llm.prompts[0]
    counts = build_outlines(show, OutlineLLM(), sleep=lambda s: None)
    assert counts == {"written": 1, "failed": 0, "already": 2}


def test_build_outlines_stops_at_the_rate_limit(show):  # noqa: F811
    counts = build_outlines(show, OutlineLLM(fail_on={2}), sleep=lambda s: None)
    assert counts == {"written": 1, "failed": 1, "already": 0}


# ---------------------------------------------------------------- call budget


def test_governor_counts_per_pacific_day_and_per_minute():
    from zoneinfo import ZoneInfo

    from podcast_skill.server.budget import CallGovernor, MeteredLLM
    from podcast_skill.server.store import MemoryStore

    israel = ZoneInfo("Asia/Jerusalem")
    clock = {"now": dt.datetime(2026, 12, 16, 9, 0, tzinfo=israel), "mono": 0.0}
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        clock["mono"] += seconds

    governor = CallGovernor(MemoryStore(), "m", per_day=3, per_minute=2, now=lambda: clock["now"],
                            monotonic=lambda: clock["mono"], sleep=sleep, max_wait=70)

    class Inner:
        model = "m"

        def generate(self, system, prompt, **kwargs):
            return "x"

    llm = MeteredLLM(Inner(), governor)
    assert governor.left() == 3
    llm.generate("s", "p")
    llm.generate("s", "p")
    assert slept == []
    llm.generate("s", "p")          # third call in the same minute waits for a slot
    assert slept and slept[0] == pytest.approx(60.05)
    assert governor.left() == 0
    with pytest.raises(LLMError, match="daily limit"):
        llm.generate("s", "p")
    clock["now"] = dt.datetime(2026, 12, 16, 9, 59, tzinfo=israel)   # still 23:59 Pacific
    assert governor.left() == 0
    clock["now"] = dt.datetime(2026, 12, 16, 10, 0, tzinfo=israel)   # midnight Pacific
    assert governor.left() == 3


def test_governor_refuses_a_long_wait_and_gives_the_call_back():
    from podcast_skill.server.budget import CallGovernor
    from podcast_skill.server.store import MemoryStore

    governor = CallGovernor(MemoryStore(), "m", per_day=10, per_minute=1, monotonic=lambda: 0.0,
                            sleep=lambda s: None, max_wait=5)
    governor.acquire()
    with pytest.raises(LLMError, match="per-minute"):
        governor.acquire()
    assert governor.left() == 9


# ---------------------------------------------------------------- episodes named in the question


def _episodes():
    from podcast_skill.episodes_csv import Episode

    rows = [(27, "פרק 27 - פחדים", "27", "2019-01-01"), (237, "פרק 237 - למה צריך לתקן אותי", "237", "2026-06-01"),
            (248, "פרק  248  - המבט הדואג", "248", "2026-10-20"), (249, "פרק 249 - הפציעות שלנו", "249", "2026-11-01"),
            (250, "כשאמא ואבא רבים -  פרק חינם בלעדי למאזיני הפודקאסט", "", "2026-11-03"),
            (252, "פרק בונוס בלי תמלול", "", "2026-11-05"),
            (66, "אמא אמא. עינת נתן והילה קורח - פרק 66 - לשחרר שליטה", "66", "2020-05-01"),
            (253, "להיוולד מתוך מגלשה ירוקה - פרק בונוס", "", "2026-11-06")]
    return {i: Episode(id=i, title=t, episode_number=n, pub_date=d) for i, t, n, d in rows}


def test_episodes_in_question():
    from podcast_skill.agent import episodes_in_question

    episodes, searchable = _episodes(), {27, 66, 237, 248, 249, 250, 253}
    find = lambda q: episodes_in_question(q, episodes, searchable)  # noqa: E731
    assert [e for e, _ in find("מה אמרו בפרק המבט הדואג?")] == [248]
    assert [e for e, _ in find("על מה דיברו בפרק האחרון?")] == [249]       # numbered beats a newer bonus
    assert [e for e, _ in find("מה אמרו על לשחרר שליטה?")] == [66]          # older "<show> - פרק N - <topic>" title
    assert [e for e, _ in find("מה היה בפרק 237")] == [237]
    assert [e for e, _ in find("what was episode 249 about?")] == [249]
    assert [e for e, _ in find("כשאמא ואבא רבים, מה עושים?")] == [250]
    assert find("הילד שלי מלא פחדים בלילה") == []        # one-word title, no "episode": not a match
    assert [e for e, _ in find("בפרק פחדים, מה אמרו?")] == [27]
    assert find("איך מתמודדים עם התקפי זעם?") == []


def test_named_episode_passages_come_first(agent_show):
    llm = ScriptedLLM(answer("ok [P1]"))
    result = make(agent_show, llm).ask("what was episode 2 about?")
    prompt = first_prompt(llm)
    assert prompt.startswith('The question is about Episode #2 "Episode 2"')
    assert "[P1] Episode #2" in prompt and "(the start of the episode)" in prompt
    assert result.references[0].episode_id == 2


def test_outline_sections_can_be_cited(agent_show, show):  # noqa: F811
    outlines_path(show).write_text(json.dumps({"episodes": {"1": {
        "summary": "About food.", "sections": [{"start": "0:30", "title": "Dinner", "gist": "Dinner time."}]}}}),
        encoding="utf-8")
    def reply(history):   # cite the outline section by the id the prompt gave it
        pid = history[0].split("] 0:30 Dinner")[0].rsplit("[", 1)[-1]
        return answer(f"Dinner [{pid}] and [P7:10] [P29:00, P47:00].")

    result = make(agent_show, ScriptedLLM(reply)).ask("what was episode 1 about?")
    assert result.answer == "Dinner [1] and."
    assert result.references[0].episode_id == 1 and result.references[0].t_start == 30


def test_leftover_tags_are_removed():
    text, order = renumber_passage_markers("A [P1] b [P7:10] c [P2, P99] d [12:30].", ["P1", "P2"])
    assert text == "A [1] b c [2] d."
