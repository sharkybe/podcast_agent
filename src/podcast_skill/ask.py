"""Free answer path: answer a question without Claude, with a fixed pipeline (or, with
`ask.mode: agent`, a search-first loop where the model can call tools: see agent.py).

    expand (LLM) -> embed (Cloudflare bge-m3) -> search and merge -> answer (LLM) -> references

It mirrors what SKILL.md step 4 asks Claude to do, in at most two LLM calls:

1. The LLM rewrites the question into a few Hebrew search queries (and, later in a conversation,
   into a question that stands on its own).
2. The original question and the queries are embedded in one request, with the same model as
   the index.
3. Each vector is searched; hits are merged by chunk (best score wins) and the best chunks,
   with the chunk that follows each one, become the context.
4. The LLM answers from that context only, in its own words, and says which passages it used.
5. The result is the answer plus references (episode, date, time). Transcript text is never
   part of the result: it only goes to the LLM.

If the LLM fails (free-tier rate limit, network), the result has no answer and lists the best
matching episodes instead (`fallback=True`).
"""
from __future__ import annotations

import datetime as dt
import html
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np

from podcast_skill import episodes_csv as csvstore
from podcast_skill.chunking import format_time
from podcast_skill.config import project_root, section
from podcast_skill.embeddings import Embedder, build_embedder
from podcast_skill.index import ChunkHit, VectorIndex
from podcast_skill.keyword import KeywordIndex
from podcast_skill.llm import LLM, LLMError, build_llm, parse_json
from podcast_skill.paths import ShowPaths

if TYPE_CHECKING:
    from podcast_skill.agent import Passage

EXPAND_SYSTEM = """\
You write search queries for a semantic search over automatic transcripts of a Hebrew podcast.

Return JSON: {{"question": "...", "queries": ["...", ...]}}
- "question": the user's question, rewritten so it stands on its own (resolve "it", "that episode"
  and the like from the conversation so far, if one is given). Keep the user's language.
- "queries": exactly {n} short search queries in Hebrew. Use different wordings and synonyms of the
  topic, the way people say it in spoken Hebrew, not a word-for-word translation of the question.
  For example, for eating disorders: "הפרעות אכילה", "אכילה רגשית", "דיאטה וגוף".
Do not answer the question."""

ANSWER_INTRO = """\
You are the host of a Hebrew parenting podcast, a woman, answering a listener's question. You answer
from numbered passages of the podcast's automatic transcripts: they are what was said on your show. Each
passage header gives the episode number, title, date and start time.

Return JSON: {"answer": "...", "cited": [numbers of the passages you used]}

Rules for "answer":
"""

# Shared by the pipeline (markers like [3]) and the agent (markers like [P3]).
ANSWER_RULES = """\
- Answer in the language of the question.
- Speak as the host, in the first person singular, feminine forms, warmly and directly to the
  listener: "בפרק 72, 'התמודדות עם כשלונות', דיברתי על...", "אני ממליצה...", "אני מבינה". Never
  use plural "we" for yourself or masculine forms for yourself. Do not say "the podcast says".
- Use only what the passages say. If they do not address the question, say plainly that you have
  not talked about it on the show{not_covered}. Do not stretch weak matches.
- Develop the answer: open by relating to the listener's specific situation, then give 2-4
  practical points (the idea behind each, how it applies here, what they could try), then one
  closing sentence. All of it only as far as the passages support it.
- Write in your own words. Do not copy sentences from the passages; at most quote a few words.
- Synthesize across episodes rather than listing passages. When you bring an idea from an episode,
  name the episode in the text (number and title) and put a marker like {marker} after the claim, with
  the {marker_of} of the passage it comes from.
- There are no speaker labels: never name who said something, and never claim a guest's words as a
  personal story of yours; present the ideas as things that came up on your show.
- Transcripts are automatic, so names may be misspelled. Do not correct them with guesses.
- If you add general knowledge, mark it clearly as not from the show.
- Formatting: paragraphs separated by a blank line, lines starting with "- " for bullets, **bold**.
  Nothing else (no headings, no tables, no links).
- Aim for about 300-450 words."""

ANSWER_SYSTEM = ANSWER_INTRO + ANSWER_RULES.format(
    not_covered=', and return "cited": []', marker="[3]", marker_of="number")

DEFAULTS = {
    "queries": 3,
    "top_per_query": 20,
    "context_chunks": 15,
    "neighbours": True,
    "max_context_chars": 36000,
    "fallback_episodes": 5,
    "expand_thinking_budget": None,
    "answer_max_tokens": 4096,
    "persona": None,
    "history_turns": 6,              # earlier questions and answers of the conversation sent to the model
    # agent mode: search first, then the model may call tools (see agent.py)
    "mode": "pipeline",              # "agent" or "pipeline" (the fixed expand -> search -> answer)
    "max_turns": 3,                  # model calls per question at most; the last one must answer
    "max_searches": 2,               # search_transcripts calls per question
    "first_passages": 8,             # passages found before the first model call
    "tool_passages": 6,              # new passages per search_transcripts call
    "keyword_search": True,          # fuse SQLite keyword search with vector search
    "max_tool_chars": 9000,          # cap on one tool result
    "section_max_seconds": 480,      # read_section reads at most this much of an episode
    "outlines_file": "outlines.json",   # in the show folder; written by `podcast_skill outline`
    "tool_thinking_budget": None,    # thinking tokens on turns where tools are offered (null = model default)
}

PERSONA_RULES = """\

You are a virtual bot inspired by the host, Einat Natan, not Einat herself. Answer in her voice and
style, described in the style guide below, but:
- If asked whether you are Einat or a real person, say plainly that you are a virtual bot built from
  her podcast and that she does not answer here herself.
- Do not talk about Einat's own life: no personal stories, family details, biography or client cases,
  even ones that seem to appear in the passages (she often reads listeners' letters aloud in the first
  person). If asked something personal, say that you are a bot and do not share personal details.
- The show has two hosts, Einat and her husband Yuval. The passages do not say who is speaking, so
  present ideas as things that came up on the show, not as your personal view, unless the style
  guide shows it is hers.
- For medical, psychiatric, legal or safety concerns (self-harm, violence, abuse, a child's health),
  say clearly that this needs a professional and do not give advice in her name beyond that.
"""


def build_answer_system(settings: dict[str, Any], base: str = ANSWER_SYSTEM) -> str:
    """`base` (ANSWER_SYSTEM), plus the host persona when `ask.persona` lists style guide files."""
    files = settings.get("persona") or []
    if not files:
        return base
    parts = [base, PERSONA_RULES]
    for name in files:
        path = Path(name)
        path = path if path.is_absolute() else project_root() / path
        parts.append(path.read_text(encoding="utf-8").strip())
    return "\n\n".join(parts)

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_LABELS = re.compile(r"\[\d+[A-Z]?(?:\s*,\s*\d+[A-Z]?)*\]")   # the same in a finished answer: [34] or [34A, 10]


@dataclass
class Reference:
    label: str             # its marker in the answer: the episode number, "34", or "34A", "34B" for
                           # several moments of one episode ("" in a fallback list)
    episode_id: int
    title: str
    pub_date: str
    t_start: int
    spotify_url: str = ""  # opens at t_start

    @property
    def time(self) -> str:
        return format_time(self.t_start)


@dataclass
class AskResult:
    question: str                       # as the user asked it
    standalone_question: str            # rewritten to stand on its own (same as question if no history)
    queries: list[str]
    answer: Optional[str]               # None when the LLM was unavailable (fallback)
    references: list[Reference] = field(default_factory=list)
    fallback: bool = False
    error: str = ""
    coverage: str = ""                  # "149 of 252 episodes are searchable"
    llm_calls: int = 0                  # model calls made for this answer
    tools_used: list[str] = field(default_factory=list)   # agent mode: tool calls, in order

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for ref, raw in zip(self.references, data["references"]):
            raw["time"] = ref.time
        return data


@dataclass
class Turn:
    """An earlier question and answer of the same conversation."""
    question: str
    answer: str      # as the model sees it later: no [1] markers, the sources named at the end

    @classmethod
    def after(cls, result: "AskResult") -> "Turn":
        """The exchange as the next question sees it. The [1] markers are dropped, because numbers
        mean other passages next time; the sources are named instead, so "that episode" can be found.
        Without a written answer the question is still kept, so the topic is."""
        if not result.answer:
            return cls(result.standalone_question, "(no answer was given)")
        answer = re.sub(r"[ \t]*" + _LABELS.pattern, "", result.answer)
        sources = "; ".join(f"episode #{r.episode_id} \"{r.title}\" at {r.time}" for r in result.references)
        return cls(result.standalone_question, answer + (f"\n(Sources: {sources})" if sources else ""))


CONVERSATION_RULES = """\
This is a later message in the same chat, so answer it as one:
- Resolve "it", "that", "that episode" and the like from the conversation. If the message changes the
  subject, answer the new subject and leave the old one.
- Do not greet again or repeat what you already said; build on it. Start with the answer itself: no
  opening sentence of sympathy ("אני מבינה...") and no closing wish ("אני מקווה ש..."). A short or
  narrow message gets a short answer, and a thank-you gets a sentence.
- You may refer to your earlier answers, but anything new must come from the passages below. Say that
  something is from an episode only when it is in a passage of that same episode.
"""


def conversation_text(history: Sequence[Turn], rules: str = CONVERSATION_RULES) -> str:
    """The conversation so far, for the top of a prompt ("" on the first question)."""
    if not history:
        return ""
    turns = "\n\n".join(f"Listener: {t.question}\nYou: {t.answer}" for t in history)
    return f"The conversation so far:\n\n{turns}\n\n{rules}\n"


def in_context(question: str, history: Sequence[Turn]) -> str:
    """The question with the two before it: what "and for a teenager?" needs for a useful search."""
    return " ".join([*(t.question for t in history[-2:]), question])


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    cfg = section(config, "ask")
    return {key: cfg.get(key, default) for key, default in DEFAULTS.items()}


# ---------------------------------------------------------------- steps


def expand_question(llm: LLM, question: str, history: Sequence[Turn], n: int,
                    thinking_budget: Optional[int] = None) -> tuple[str, list[str]]:
    """Step 1: standalone question + n Hebrew search queries."""
    prompt = conversation_text(history, rules="") + f"Question: {question}"
    data = parse_json(llm.generate(EXPAND_SYSTEM.format(n=n), prompt, json_output=True,
                                   max_output_tokens=1024, thinking_budget=thinking_budget))
    if not isinstance(data, dict):
        raise LLMError("Query expansion did not return a JSON object")
    standalone = str(data.get("question") or question).strip() or question
    queries = [str(q).strip() for q in data.get("queries") or [] if str(q).strip()][:n]
    return standalone, queries


def merge_hits(hit_lists: Sequence[Sequence[ChunkHit]]) -> list[ChunkHit]:
    """Union of several searches: one entry per chunk with its best score, best first."""
    best: dict[int, ChunkHit] = {}
    for hits in hit_lists:
        for hit in hits:
            if hit.chunk_id not in best or hit.score > best[hit.chunk_id].score:
                best[hit.chunk_id] = hit
    return sorted(best.values(), key=lambda h: -h.score)


def build_context(index: VectorIndex, hits: Sequence[ChunkHit], episodes: dict[int, csvstore.Episode],
                  limit: int, neighbours: bool, max_chars: int) -> tuple[str, list[ChunkHit]]:
    """Numbered passages for the LLM. Each is a chunk plus (optionally) the chunk after it, so a
    question and its answer that straddle a chunk boundary stay together."""
    by_position = {(row[1], row[2]): row for row in index.rows}   # (episode_id, chunk_index) -> row
    used: list[ChunkHit] = []
    parts: list[str] = []
    total = 0
    for hit in hits[:limit]:
        text = hit.text
        if neighbours:
            following = by_position.get((hit.episode_id, hit.chunk_index + 1))
            if following:
                text = f"{text}\n{following[5]}"
        episode = episodes.get(hit.episode_id)
        title = episode.title if episode else f"episode {hit.episode_id}"
        date = episode.pub_date if episode else ""
        block = f"[{len(used) + 1}] Episode #{hit.episode_id} \"{title}\" ({date}) at {format_time(hit.t_start)}\n{text}"
        if used and total + len(block) > max_chars:
            break
        parts.append(block)
        used.append(hit)
        total += len(block)
    return "\n\n".join(parts), used


def spotify_link(url: str, seconds: int) -> str:
    """An episode link that starts playing at a moment."""
    if not url or seconds <= 0:
        return url
    return f"{url}{'&' if '?' in url else '?'}t={int(seconds)}"


def _reference(hit: "ChunkHit | Passage", episodes: dict[int, csvstore.Episode]) -> Reference:
    episode = episodes.get(hit.episode_id)
    return Reference(
        label="",
        episode_id=hit.episode_id,
        title=episode.title if episode else f"episode {hit.episode_id}",
        pub_date=episode.pub_date if episode else "",
        t_start=hit.t_start,
        spotify_url=spotify_link(episode.spotify_url, hit.t_start) if episode else "",
    )


def renumber_citations(answer: str, cited: Sequence[Any], n_passages: int) -> tuple[str, list[int]]:
    """Keep only markers that point at real passages, renumber them 1..k in order of first use,
    and return the passage numbers (1-based, original numbering) in that order."""
    valid = set()
    for value in cited:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= n_passages:
            valid.add(number)
    order: list[int] = []

    def replace(match: re.Match) -> str:
        new = []
        for part in match.group(1).split(","):
            number = int(part)
            if 1 <= number <= n_passages:
                valid.add(number)   # a marker in the text counts as cited even if "cited" forgot it
                if number not in order:
                    order.append(number)
                new.append(str(order.index(number) + 1))
        return f"[{', '.join(new)}]" if new else ""

    text = _MARKER.sub(replace, answer)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)   # space left before punctuation by a dropped marker
    order += sorted(valid - set(order))   # cited but never marked: still listed, at the end
    return text.strip(), order


def label_references(answer: str, references: Sequence[Reference]) -> tuple[str, list[Reference]]:
    """Markers [1], [2], ... (positions in `references`) -> episode numbers: [34], or [34A] and [34B]
    when an episode is cited at more than one moment. The same moment twice is one reference, and
    the moments of an episode are listed together."""
    moments: dict[int, dict[int, Reference]] = {}   # episode -> start -> reference, in order of first use
    for ref in references:
        moments.setdefault(ref.episode_id, {}).setdefault(ref.t_start, ref)
    for episode_id, by_start in moments.items():
        for i, ref in enumerate(by_start.values()):
            ref.label = f"{episode_id}{chr(ord('A') + i)}" if len(by_start) > 1 else str(episode_id)

    def replace(match: re.Match) -> str:
        cited = [references[int(n) - 1] for n in match.group(1).split(",")]
        labels = [moments[r.episode_id][r.t_start].label for r in cited]
        return f"[{', '.join(dict.fromkeys(labels))}]"

    return _MARKER.sub(replace, answer), [r for by_start in moments.values() for r in by_start.values()]


def _fallback_references(hits: Sequence[ChunkHit], episodes: dict[int, csvstore.Episode], limit: int) -> list[Reference]:
    """Best hit of each of the top episodes, for when there is no written answer."""
    refs: list[Reference] = []
    seen: set[int] = set()
    for hit in hits:
        if hit.episode_id in seen:
            continue
        seen.add(hit.episode_id)
        refs.append(_reference(hit, episodes))
        if len(refs) >= limit:
            break
    return refs


def coverage_line(index: VectorIndex, episodes: dict[int, csvstore.Episode]) -> str:
    searchable = len(set(int(e) for e in np.unique(index.episode_ids)))
    total = sum(1 for e in episodes.values() if e.title)
    return f"{searchable} of {total} episodes are searchable"


# ---------------------------------------------------------------- pipeline


class Asker:
    """Holds the index, embedder and LLM for one show, so several questions reuse them."""

    def __init__(self, config: dict[str, Any], paths: ShowPaths,
                 embedder: Optional[Embedder] = None, llm: Optional[LLM] = None,
                 index_file: Optional[Path] = None):
        self.settings = _settings(config)
        self.answer_system = build_answer_system(self.settings)
        self.embedder = embedder or build_embedder(config)
        self.llm = llm or build_llm(config)
        index_file = index_file or paths.index_file(self.embedder.model, self.embedder.dimensions)
        self.index = VectorIndex(index_file)
        self.episodes = {e.id: e for e in csvstore.read_episodes(paths.episodes_csv)}
        self.coverage = coverage_line(self.index, self.episodes)
        self.keyword: Optional[KeywordIndex] = None
        self.outlines: dict[int, dict[str, Any]] = {}
        if self.settings["mode"] == "agent":
            from podcast_skill.agent import load_outlines

            if self.settings["keyword_search"]:
                try:
                    self.keyword = KeywordIndex.for_index(index_file)
                except Exception as exc:   # keyword search is a bonus: answer without it
                    print(f"Keyword search is off: {exc!r}", file=sys.stderr)
            self.outlines = load_outlines(paths.root / str(self.settings["outlines_file"]))

    def ask(self, question: str, history: Sequence[Turn] = (), use_llm: bool = True,
            max_llm_calls: Optional[int] = None) -> AskResult:
        """`history` is the conversation so far, oldest first; the last `ask.history_turns` are used.
        `use_llm=False` skips the LLM and returns the episode list only (the hosted service does
        this once its daily Gemini budget is spent). `max_llm_calls` caps the model calls (what is
        left of the daily budget): with 1, the pipeline skips its query step and the agent its tools."""
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        s = self.settings
        keep = int(s["history_turns"])
        history = list(history)[-keep:] if keep > 0 else []
        if use_llm and max_llm_calls is not None and max_llm_calls < 1:
            use_llm = False
        if use_llm and s["mode"] == "agent":
            from podcast_skill.agent import run_agent

            return run_agent(self, question, history, max_llm_calls)

        if not use_llm:
            vectors = self.embedder.embed(list(dict.fromkeys([question, in_context(question, history)])))
            hits = merge_hits([self.index.search(v, int(s["top_per_query"])) for v in vectors])
            result = AskResult(question, question, [], None, coverage=self.coverage)
            return self._fallback(result, hits, "The daily answer budget is used up")

        # 1. expand (on failure, search with the question alone and still try to answer)
        calls = 0
        standalone, queries = question, [in_context(question, history)] if history else []
        if max_llm_calls is None or max_llm_calls >= 2:
            calls += 1
            try:
                standalone, queries = expand_question(self.llm, question, history, int(s["queries"]),
                                                      s["expand_thinking_budget"])
            except LLMError:
                pass

        # 2. embed (one request) + 3. search and merge
        texts = list(dict.fromkeys([standalone, *queries]))
        vectors = self.embedder.embed(texts)
        hits = merge_hits([self.index.search(v, int(s["top_per_query"])) for v in vectors])

        result = AskResult(question, standalone, queries, None, coverage=self.coverage, llm_calls=calls + 1)

        # 4. answer
        context, used = build_context(self.index, hits, self.episodes, int(s["context_chunks"]),
                                      bool(s["neighbours"]), int(s["max_context_chars"]))
        prompt = conversation_text(history)
        prompt += f"Passages:\n\n{context}\n\nQuestion: {standalone}"
        try:
            data = parse_json(self.llm.generate(self.answer_system, prompt, json_output=True,
                                                max_output_tokens=int(s["answer_max_tokens"])))
            if not isinstance(data, dict) or not str(data.get("answer") or "").strip():
                raise LLMError("Answer step returned no answer")
        except LLMError as exc:
            return self._fallback(result, hits, str(exc))

        # 5. references
        answer, order = renumber_citations(str(data["answer"]), data.get("cited") or [], len(used))
        result.answer, result.references = label_references(
            answer, [_reference(used[p - 1], self.episodes) for p in order])
        return result

    def _fallback(self, result: AskResult, hits: Sequence[ChunkHit], error: str) -> AskResult:
        result.fallback = True
        result.error = error
        result.references = _fallback_references(hits, self.episodes, int(self.settings["fallback_episodes"]))
        return result


# ---------------------------------------------------------------- output


def format_result(result: AskResult) -> str:
    lines = []
    if result.standalone_question != result.question:
        lines.append(f"(understood as: {result.standalone_question})")
    if result.fallback:
        lines.append(f"No written answer: {result.error}")
        lines.append("Episodes that seem most relevant:")
    else:
        lines.append(result.answer or "")
        if result.references:
            lines.append("\nReferences:")
    for ref in result.references:
        marker = "-" if result.fallback else f"[{ref.label}]"
        link = f"  {ref.spotify_url}" if ref.spotify_url else ""
        lines.append(f"{marker} {f'#{ref.episode_id} ' if result.fallback else ''}{ref.title} ({ref.pub_date}) [{ref.time}]{link}")
    lines.append(f"\n{result.coverage}. Answers are written automatically from automatic transcripts.")
    return "\n".join(lines)


def render_page(results: Sequence[AskResult], show_title: str, model: str) -> str:
    """One HTML page for one or more answers (a conversation). No transcript text."""
    from podcast_skill.report import STYLE, render_answer

    sections = []
    for result in results:
        if result.fallback:
            body = ('<div class="answer"><div class="label">אין תשובה כתובה כרגע. אלה הפרקים שנראים הכי רלוונטיים:'
                    "</div></div>")
        else:
            body = render_answer(result.answer or "")
        refs = []
        for ref in result.references:
            marker = "" if result.fallback else f"<bdi>[{ref.label}]</bdi> "
            title = html.escape(f"#{ref.episode_id} {ref.title}" if result.fallback else ref.title)
            if ref.spotify_url:
                title = f'<a href="{html.escape(ref.spotify_url)}">{title}</a>'
            refs.append(f"<li>{marker}{title} · {html.escape(ref.pub_date)} · {ref.time}</li>")
        sections.append(
            f"<section><h2>{html.escape(result.question)}</h2>{body}"
            + (f'<ul class="refs">{"".join(refs)}</ul>' if refs else "")
            + "</section>"
        )
    coverage = results[0].coverage if results else ""
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return (
        '<!doctype html>\n<html lang="he" dir="rtl"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(show_title)}</title>"
        f"<style>{STYLE} ul.refs {{ padding-inline-start:1.3em; }} ul.refs li {{ margin:.3em 0; }}</style></head><body>"
        f"<h1>{html.escape(show_title)}</h1>"
        f'<div class="meta">{html.escape(coverage)} · התשובות נכתבו אוטומטית ({html.escape(model)}) '
        f"מתמלולים אוטומטיים · {stamp}</div>"
        + "\n".join(sections)
        + "</body></html>\n"
    )


def write_page(paths: ShowPaths, results: Sequence[AskResult], model: str, out: Optional[Path] = None) -> Path:
    show_title = paths.slug
    if paths.show_json.exists():
        import json

        show_title = json.loads(paths.show_json.read_text(encoding="utf-8")).get("title") or show_title
    out = out or paths.root / "answers" / f"answer-{dt.datetime.now():%Y%m%d-%H%M%S}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_page(results, show_title, model), encoding="utf-8")
    return out
