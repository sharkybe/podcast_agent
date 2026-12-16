"""Agent mode of the free answer path (`ask.mode: agent`): search first, then let the model look further.

    search (no model) -> model turn with passages + tools -> [tools -> model turn]* -> answer

1. The question is embedded once and searched two ways, by meaning (vectors) and by words (SQLite
   keyword search), and the two rankings are fused. The best `first_passages` go to the model.
2. The model either answers right away (most questions: one model call) or calls tools:
   - search_transcripts: up to 3 Hebrew phrasings in one call, optionally inside one episode
     (one embedding request; at most `max_searches` per question);
   - read_around: the chunks before and after a passage, joined into one stretch;
   - read_section: a stretch of an episode by time;
   - episode_outline: a summary and sections with start times (only when `outlines.json` exists);
   - find_episodes: episodes by title words, number, date or "the latest".
   Only search_transcripts calls an API (the embedding); the rest read local data.
3. At most `max_turns` model calls (fewer when the daily Gemini budget is short). On the last one
   the tools are switched off, so the model has to answer.

Every passage the model sees has an id (P1, P2, ...) that stays the same across turns. The answer
cites them as [P3]; the markers are renumbered [1], [2], ... and become references (episode,
date, time). As in the pipeline, transcript text never leaves the server.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from podcast_skill.ask import (
    ANSWER_RULES, AskResult, Reference, Turn, _fallback_references, build_answer_system, merge_hits,
)
from podcast_skill.chunking import format_time
from podcast_skill.index import ChunkHit, stitch
from podcast_skill.keyword import rrf
from podcast_skill.llm import LLMError, ModelReply, ToolCall, ToolResults, ToolSpec
from podcast_skill.passage import parse_time

if TYPE_CHECKING:
    from podcast_skill.ask import Asker

AGENT_INTRO = """\
You are the host of a Hebrew parenting podcast, a woman, answering a listener's question from your
show's automatic transcripts: they are what was said on your show. A first search already found some
passages. Each has an id like [P3] and a header with the episode number, title, date and start time.
You can call tools to look further before you answer.

When to use tools:
- If the passages answer the question well, answer right away. Most questions need no tools.
- search_transcripts: when the passages miss the topic, or a part of a question with several parts.
  Write short Hebrew queries the way people say it in spoken Hebrew, with synonyms, up to 3 in one
  call. Give an episode number to search inside one episode.
- read_around: when a passage is cut off, or the answer seems to continue before or after it.
- read_section: to read a stretch of an episode by time.{outline_hint}
- find_episodes: for questions about episode numbers, dates, the latest episodes or a title.
- Ask for several tools in one turn when you need several. You have {turns} turns in all; on the last
  one tools are off and you must answer.

Write the final answer as plain text (not JSON). Rules for the answer:
"""

OUTLINE_HINT = """
- episode_outline: a summary of an episode and its sections with start times. Use it when the
  question is about a whole episode, or to see where in an episode a topic comes up."""

AGENT_RULES = ANSWER_RULES.format(not_covered=", with no markers", marker="[P3]", marker_of="id")

_MARKER = re.compile(r"\[\s*(P?\d+(?:\s*,\s*P?\d+)*)\s*\]", re.IGNORECASE)

PASSAGES_FOUND = "Passages from a first search:"


def build_agent_system(settings: dict[str, Any], turns: int, has_outlines: bool) -> str:
    intro = AGENT_INTRO.format(turns=turns, outline_hint=OUTLINE_HINT if has_outlines else "")
    return build_answer_system(settings, intro + AGENT_RULES)


def tool_specs(has_outlines: bool) -> list[ToolSpec]:
    specs = [
        ToolSpec("search_transcripts", "Search the show's transcripts by meaning and by words. Returns new passages.", {
            "type": "object",
            "properties": {
                "queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3,
                            "description": "1 to 3 short search queries in Hebrew, different wordings of the topic"},
                "episode": {"type": "integer", "description": "Only search this episode number (optional)"},
            },
            "required": ["queries"],
        }),
        ToolSpec("read_around", "Read the transcript just before and after a passage, as one stretch.", {
            "type": "object",
            "properties": {
                "passage": {"type": "string", "description": "A passage id, like P3"},
                "before": {"type": "integer", "minimum": 0, "maximum": 2,
                           "description": "Chunks to add before it, about 40 seconds each (default 1)"},
                "after": {"type": "integer", "minimum": 0, "maximum": 3,
                          "description": "Chunks to add after it (default 2)"},
            },
            "required": ["passage"],
        }),
        ToolSpec("read_section", "Read a stretch of one episode by time (at most about 8 minutes).", {
            "type": "object",
            "properties": {
                "episode": {"type": "integer", "description": "Episode number"},
                "start": {"type": "string", "description": "Start time, m:ss or h:mm:ss"},
                "end": {"type": "string", "description": "End time, m:ss or h:mm:ss"},
            },
            "required": ["episode", "start", "end"],
        }),
        ToolSpec("find_episodes", "Find episodes by words in the title, number, date range, or the latest ones.", {
            "type": "object",
            "properties": {
                "title_words": {"type": "string", "description": "Words that appear in the episode title"},
                "number": {"type": "integer", "description": "Episode number"},
                "from_date": {"type": "string", "description": "YYYY-MM-DD"},
                "to_date": {"type": "string", "description": "YYYY-MM-DD"},
                "latest": {"type": "integer", "description": "The N most recent episodes"},
            },
        }),
    ]
    if has_outlines:
        specs.append(ToolSpec("episode_outline", "An episode's summary and its sections with start times.", {
            "type": "object",
            "properties": {"episode": {"type": "integer", "description": "Episode number"}},
            "required": ["episode"],
        }))
    return specs


def load_outlines(path: Path) -> dict[int, dict[str, Any]]:
    """Episode outlines written by `podcast_skill outline` (missing file: none)."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): value for key, value in (data.get("episodes") or {}).items()}


@dataclass
class Passage:
    pid: str
    episode_id: int
    first_index: int     # chunk_index range in the episode
    last_index: int
    t_start: int


class AgentRun:
    """The state of one question: the passages shown so far and the tools' budget."""

    def __init__(self, asker: "Asker", search: Callable[[Sequence[str], Optional[int], int], list[ChunkHit]]):
        self.asker = asker
        self.s = asker.settings
        self.search = search
        self.passages: dict[str, Passage] = {}
        self.shown: set[tuple[int, int]] = set()   # (episode_id, chunk_index) already in front of the model
        self.searches = 0
        self.queries: list[str] = []      # what the model searched for, for the log
        self.tools_used: list[str] = []

    # ------------------------------------------------------------ passages

    def _episode_header(self, episode_id: int) -> str:
        episode = self.asker.episodes.get(episode_id)
        title = episode.title if episode else f"episode {episode_id}"
        date = episode.pub_date if episode else ""
        return f"Episode #{episode_id} \"{title}\" ({date})"

    def add(self, episode_id: int, chunks: Sequence[ChunkHit], note: str = "") -> str:
        """Register consecutive chunks of one episode as a new passage; return it as text."""
        pid = f"P{len(self.passages) + 1}"
        first, last = chunks[0], chunks[-1]
        self.passages[pid] = Passage(pid, episode_id, first.chunk_index, last.chunk_index, first.t_start)
        self.shown.update((episode_id, c.chunk_index) for c in chunks)
        header = f"[{pid}] {self._episode_header(episode_id)} at {format_time(first.t_start)}{note}"
        return f"{header}\n{stitch([c.text for c in chunks])}"

    def chunk_range(self, episode_id: int, first: int, last: int) -> list[ChunkHit]:
        return [c for c in self.asker.index.episode_chunks(episode_id) if first <= c.chunk_index <= last]

    def with_next(self, hit: ChunkHit) -> list[ChunkHit]:
        """A hit plus the chunk after it (`ask.neighbours`), so an answer that runs past it stays whole."""
        last = hit.chunk_index + (1 if self.s["neighbours"] else 0)
        return self.chunk_range(hit.episode_id, hit.chunk_index, last) or [hit]

    def present(self, hits: Sequence[ChunkHit], limit: int) -> list[str]:
        """The best hits not shown yet, as new passages."""
        blocks: list[str] = []
        for hit in hits:
            if len(blocks) >= limit:
                break
            if (hit.episode_id, hit.chunk_index) in self.shown:
                continue
            blocks.append(self.add(hit.episode_id, self.with_next(hit)))
        return blocks

    def cap(self, text: str) -> str:
        limit = int(self.s["max_tool_chars"])
        return text if len(text) <= limit else text[:limit] + "\n(cut here: too long)"

    # ------------------------------------------------------------ tools

    def run(self, call: ToolCall) -> str:
        self.tools_used.append(call.name)
        handler = getattr(self, f"tool_{call.name}", None)
        if handler is None:
            return f"Unknown tool {call.name}."
        try:
            return self.cap(handler(**call.args))
        except TypeError as exc:   # wrong or missing arguments
            return f"Bad arguments for {call.name}: {exc}"
        except ValueError as exc:
            return f"{call.name} failed: {exc}"

    def tool_search_transcripts(self, queries: Any, episode: Optional[int] = None) -> str:
        if self.searches >= int(self.s["max_searches"]):
            return "No more searches for this question. Answer from the passages you have."
        if isinstance(queries, str):
            queries = [queries]
        queries = [str(q).strip() for q in queries or [] if str(q).strip()][:3]
        if not queries:
            return "Give at least one query."
        episode_id = int(episode) if episode is not None else None
        if episode_id is not None and episode_id not in self.asker.episodes:
            return f"There is no episode #{episode_id}."
        self.searches += 1
        self.queries += queries
        hits = self.search(queries, episode_id, int(self.s["top_per_query"]))
        blocks = self.present(hits, int(self.s["tool_passages"]))
        if not blocks:
            return "Nothing new: the best matches are passages you already have."
        return "\n\n".join(blocks)

    def tool_read_around(self, passage: str, before: int = 1, after: int = 2) -> str:
        found = self.passages.get(str(passage).strip().upper())
        if found is None:
            return f"No passage {passage}. Use an id like P3 from the passages above."
        before = max(0, min(2, int(before)))
        after = max(0, min(3, int(after)))
        chunks = self.chunk_range(found.episode_id, found.first_index - before, found.last_index + after)
        if not chunks:
            return "Nothing more around that passage."
        return self.add(found.episode_id, chunks, f" (around {found.pid})")

    def tool_read_section(self, episode: int, start: str, end: str) -> str:
        episode_id = int(episode)
        chunks = self.asker.index.episode_chunks(episode_id)
        if not chunks:
            return f"Episode #{episode_id} has no searchable transcript."
        t_from, t_to = parse_time(str(start)), parse_time(str(end))
        if t_to < t_from:
            t_from, t_to = t_to, t_from
        t_to = min(t_to, t_from + int(self.s["section_max_seconds"]))
        before = [c for c in chunks if c.t_start <= t_from][-1:]   # the chunk running at the start time
        inside = [c for c in chunks if t_from < c.t_start <= t_to]
        picked = before + inside or chunks[:1]
        return self.add(episode_id, picked)

    def tool_episode_outline(self, episode: int) -> str:
        episode_id = int(episode)
        outline = self.asker.outlines.get(episode_id)
        if not outline:
            return f"No outline for episode #{episode_id}. Use search_transcripts with episode={episode_id}."
        lines = [self._episode_header(episode_id), f"Summary: {outline.get('summary', '')}"]
        for section in outline.get("sections") or []:
            lines.append(f"- {section.get('start', '')} {section.get('title', '')}: {section.get('gist', '')}")
        return "\n".join(lines)

    def tool_find_episodes(self, title_words: str = "", number: Optional[int] = None, from_date: str = "",
                           to_date: str = "", latest: Optional[int] = None) -> str:
        episodes = [e for e in self.asker.episodes.values() if e.title]
        if number is not None:
            episodes = [e for e in episodes if e.id == int(number) or e.episode_number.strip() == str(int(number))]
        if title_words.strip():
            phrase = title_words.strip().lower()
            exact = [e for e in episodes if phrase in e.title.lower()]
            words = [w for w in re.findall(r"\w+", phrase) if len(w) >= 2]
            episodes = exact or [e for e in episodes if any(w in e.title.lower() for w in words)]
        if from_date:
            episodes = [e for e in episodes if e.pub_date and e.pub_date >= from_date]
        if to_date:
            episodes = [e for e in episodes if e.pub_date and e.pub_date[:10] <= to_date]
        episodes.sort(key=lambda e: (e.pub_date, e.id), reverse=True)
        if latest:
            episodes = episodes[:max(1, int(latest))]
        if not episodes:
            return "No episode matches."
        searchable = self.asker.index.searchable_episodes
        lines = []
        for e in episodes[:15]:
            published = f", published as no. {e.episode_number}" if e.episode_number.strip() and e.episode_number.strip() != str(e.id) else ""
            state = "" if e.id in searchable else " (no transcript: cannot be read)"
            lines.append(f"#{e.id} \"{e.title}\" ({e.pub_date}){published}{state}")
        if len(episodes) > 15:
            lines.append(f"... and {len(episodes) - 15} more")
        return "\n".join(lines)


def renumber_passage_markers(answer: str, known: Sequence[str]) -> tuple[str, list[str]]:
    """[P3] markers (also [3] or [P3, P5]) -> [1], [2], ... in order of first use. Unknown ids are
    dropped. Returns the text and the passage ids in reference order."""
    known_set = set(known)
    order: list[str] = []

    def replace(match: re.Match) -> str:
        new = []
        for part in match.group(1).split(","):
            pid = "P" + part.strip().upper().lstrip("P")
            if pid in known_set:
                if pid not in order:
                    order.append(pid)
                number = str(order.index(pid) + 1)
                if number not in new:
                    new.append(number)
        return f"[{', '.join(new)}]" if new else ""

    text = _MARKER.sub(replace, answer)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    return text.strip(), order


def run_agent(asker: "Asker", question: str, history: Optional[Turn], max_llm_calls: Optional[int]) -> AskResult:
    s = asker.settings
    top = int(s["top_per_query"])
    keyword = asker.keyword

    def search(queries: Sequence[str], episode_id: Optional[int], k: int) -> list[ChunkHit]:
        """Vector search for each query (one embedding request) fused with keyword search."""
        vectors = asker.embedder.embed(list(queries))
        episode_ids = [episode_id] if episode_id is not None else None
        by_meaning = merge_hits([asker.index.search(v, k, episode_ids=episode_ids) for v in vectors])
        rankings = [[h.chunk_id for h in by_meaning]]
        if keyword is not None:
            chunk_ids = [c.chunk_id for c in asker.index.episode_chunks(episode_id)] if episode_id is not None else None
            rankings.append(keyword.search(" ".join(queries), k, chunk_ids))
        fused = rrf(rankings)
        return [hit for chunk_id, score in fused if (hit := asker.index.hit(chunk_id, score)) is not None]

    run = AgentRun(asker, search)
    texts = [question]
    if history:   # a follow-up: also search with the previous question for context
        texts.append(f"{history.question} {question}")
    first_hits = search(texts, None, top)
    result = AskResult(question, question, [], None, coverage=asker.coverage)

    turns = int(s["max_turns"])
    if max_llm_calls is not None:
        turns = min(turns, int(max_llm_calls))
    turns = max(1, turns)
    has_outlines = bool(asker.outlines)
    system = build_agent_system(s, turns, has_outlines)
    tools = tool_specs(has_outlines)

    prompt = ""
    if history:
        prompt += f"Previous question: {history.question}\nPrevious answer: {history.answer}\n\n"
    blocks = run.present(first_hits, int(s["first_passages"]))
    prompt += PASSAGES_FOUND + "\n\n" + ("\n\n".join(blocks) or "(none found)") + f"\n\nQuestion: {question}"

    messages: list = [prompt]
    answer = ""
    try:
        for turn in range(1, turns + 1):
            allow = turn < turns
            reply: ModelReply = asker.llm.chat(
                system, messages, tools, allow_tools=allow, max_output_tokens=int(s["answer_max_tokens"]),
                thinking_budget=s["tool_thinking_budget"] if allow else None,
            )
            result.llm_calls += 1
            if reply.tool_calls and allow:
                messages.append(reply)
                messages.append(ToolResults([(call, run.run(call)) for call in reply.tool_calls]))
                continue
            answer = reply.text.strip()
            break
        if not answer:
            raise LLMError("The model gave no answer")
    except LLMError as exc:
        result.tools_used, result.queries = run.tools_used, run.queries
        result.fallback = True
        result.error = str(exc)
        result.references = _fallback_references(first_hits, asker.episodes, int(s["fallback_episodes"]))
        return result

    text, order = renumber_passage_markers(answer, list(run.passages))
    result.answer = text
    result.tools_used = run.tools_used
    result.queries = run.queries
    for number, pid in enumerate(order, start=1):
        passage = run.passages[pid]
        episode = asker.episodes.get(passage.episode_id)
        result.references.append(Reference(
            number=number,
            episode_id=passage.episode_id,
            title=episode.title if episode else f"episode {passage.episode_id}",
            pub_date=episode.pub_date if episode else "",
            t_start=passage.t_start,
            spotify_url=episode.spotify_url if episode else "",
        ))
    return result
