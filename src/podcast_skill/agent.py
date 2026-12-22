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

Later in a conversation the earlier questions and answers go at the top of the prompt, and the first
search runs twice: with the question alone and with the questions before it (`first_search`).

Every passage the model sees has an id (P1, P2, ...) that stays the same across turns. The answer
cites them as [P3]; the markers become episode numbers ([34], or [34A] and [34B] for two
moments of one episode) and references (episode, date, time). As in the pipeline, transcript text never leaves the server.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from podcast_skill.ask import (
    ANSWER_RULES, AskResult, Turn, _fallback_references, _reference, build_answer_system,
    conversation_text, in_context, label_references, merge_hits,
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

Write the final answer as plain text (not JSON). Hebrew words in Hebrew letters only: never mix Latin
or Arabic letters into a Hebrew word. Rules for the answer:
"""

OUTLINE_HINT = """
- episode_outline: a summary of an episode and its sections with start times. Use it when the
  question is about a whole episode, or to see where in an episode a topic comes up."""

AGENT_RULES = ANSWER_RULES.format(not_covered=", with no markers", marker="[P3]", marker_of="id")

_MARKER = re.compile(r"\[\s*(P?\d+(?:\s*,\s*P?\d+)*)\s*\]", re.IGNORECASE)
_LEFTOVER = re.compile(r"\s*\[[^\[\]\n]*(?:\bP\d|\d:\d\d)[^\[\]\n]*\]", re.IGNORECASE)

SEARCH_HINT = """\
- The first search only knew the listener's words. If its passages miss what the message means in this
  conversation, call search_transcripts with queries that spell the subject out. If it is about an
  episode from the conversation, give that episode's number.

"""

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
        lines = [self._episode_header(episode_id) + " outline. Cite a section by its id, like a passage.",
                 f"Summary: {outline.get('summary', '')}"]
        chunks = self.asker.index.episode_chunks(episode_id)
        for section in outline.get("sections") or []:
            start = str(section.get("start", ""))
            label = f"{section.get('title', '')}: {section.get('gist', '')}"
            try:
                t = parse_time(start)
            except ValueError:
                lines.append(f"- {start} {label}")
                continue
            # the section becomes a passage too: it can be cited and read around
            at = [c for c in chunks if c.t_start <= t][-1:] or chunks[:1]
            pid = f"P{len(self.passages) + 1}"
            index = at[0].chunk_index if at else 0
            self.passages[pid] = Passage(pid, episode_id, index, index, t)
            lines.append(f"- [{pid}] {format_time(t)} {label}")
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


_EPISODE_NUMBER = re.compile(r"(?:פרק|episode|ep\.?)\s*(?:מספר|number|no\.?)?\s*#?\s*(\d{1,4})\b", re.IGNORECASE)
_LATEST = re.compile(r"(?:פרק|פרקים)\s+(?:ה)?אחרו(?:ן|נים)|האחרון של|latest episode|last episode|most recent episode",
                     re.IGNORECASE)
_TITLE_AFTER_NUMBER = re.compile(r"פרק\s*\d+\s*[-–:.]?\s*(\S.*)$")


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def title_core(title: str) -> str:
    """The distinctive part of an episode title: "פרק 248 - המבט הדואג" -> "המבט הדואג"; the older
    "<show>. <hosts> - פרק 66 - לשחרר שליטה" -> "לשחרר שליטה"; a bonus episode's
    "<name> - פרק חינם בלעדי..." -> "<name>"."""
    numbered = _TITLE_AFTER_NUMBER.search(title)
    if numbered:
        core = numbered.group(1)
    elif " - " in title:
        core = title.split(" - ")[0]
    else:
        core = title
    return _normalise(core)


def episodes_in_question(question: str, episodes: dict, searchable: set[int], limit: int = 2) -> list[tuple[int, str]]:
    """Episodes the question names, found in code so the model need not call a tool for them:
    by number ("פרק 72"), by title, or "the latest episode". Returns (episode id, how it was found)."""
    found: list[tuple[int, str]] = []

    def add(episode_id: int, how: str) -> None:
        if episode_id in searchable and all(episode_id != e for e, _ in found):
            found.append((episode_id, how))

    for match in _EPISODE_NUMBER.finditer(question):
        number = int(match.group(1))
        for e in episodes.values():
            if e.id == number or e.episode_number.strip() == str(number):
                add(e.id, f"episode number {number} in the question")
                break
    text = f" {_normalise(question)} "
    says_episode = bool(re.search(r"פרק|episode", question, re.IGNORECASE))
    for e in sorted(episodes.values(), key=lambda e: -len(title_core(e.title or ""))):
        core = title_core(e.title or "")
        if len(core) < 5 or (" " not in core and not says_episode):   # one word: only with "episode" nearby
            continue
        if f" {core} " in text or f" ה{core} " in text:
            add(e.id, "its title is in the question")
    if _LATEST.search(question):
        # numbered episodes first: the newest item in the feed is sometimes a short bonus or promo
        dated = sorted((e for e in episodes.values() if e.id in searchable and e.pub_date),
                       key=lambda e: (bool(e.episode_number.strip()), e.pub_date, e.id), reverse=True)
        if dated:
            add(dated[0].id, "the latest numbered episode with a transcript")
    return found[:limit]


_MENTIONED = re.compile(r"פרק\s+(?:הזה|ההוא)\b|פרק\s+(?:ה(?P<nth>ראשון|שני|שלישי|אחרון)\s+)?ש(?:הזכרת|ציינת|אמרת|המלצת)"
                        r"|\b(?:that|this) episode\b", re.IGNORECASE)
_NTH = {"ראשון": 0, "שני": 1, "שלישי": 2, "אחרון": -1}


def episode_from_conversation(question: str, history: Sequence[Turn], searchable: set[int]) -> Optional[tuple[int, str]]:
    """The episode meant by "that episode" (the first one named in the latest answer that names any) or
    "the first episode you mentioned" (counted over the conversation). Found in code, because the
    model tends to search for those words instead of opening the episode."""
    match = _MENTIONED.search(question)
    if not match:
        return None
    named: list[list[int]] = []   # per answer: the episodes in its text, else in its sources
    for turn in history:
        text, _, sources = turn.answer.partition("\n(Sources:")
        for part in (text, sources):
            ids = [int(n) for n in _EPISODE_NUMBER.findall(part) if int(n) in searchable]
            if ids:
                named.append(list(dict.fromkeys(ids)))
                break
    if not named:
        return None
    nth = match.group("nth")
    if nth is None:
        return named[-1][0], "mentioned earlier in the conversation"
    in_order = list(dict.fromkeys(e for ids in named for e in ids))
    index = _NTH[nth]
    return (in_order[index], "mentioned earlier in the conversation") if index < len(in_order) else None


def renumber_passage_markers(answer: str, known: Sequence[str]) -> tuple[str, list[str]]:
    """[P3] markers (also [3] or [P3, P5]) -> [1], [2], ... in order of first use. Unknown ids are
    dropped. Returns the text and the passage ids in reference order."""
    # the model sometimes writes the P of an id as a Hebrew letter: [פ7]
    answer = re.sub(r"\[[\sPpפ\d,]+\]", lambda m: m.group().replace("פ", "P"), answer)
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
    text = _LEFTOVER.sub("", text)   # anything else in brackets that looks like a passage id or a time
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    return text.strip(), order


def interleave(rankings: Sequence[Sequence[ChunkHit]]) -> list[ChunkHit]:
    """One from each ranking in turn, without repeats: each gets an equal share of the top."""
    picked: dict[int, ChunkHit] = {}
    for rank in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if rank < len(ranking):
                picked.setdefault(ranking[rank].chunk_id, ranking[rank])
    return list(picked.values())


def run_agent(asker: "Asker", question: str, history: Sequence[Turn], max_llm_calls: Optional[int]) -> AskResult:
    s = asker.settings
    top = int(s["top_per_query"])
    keyword = asker.keyword

    vectors_of: dict[str, Any] = {}

    def embed(queries: Sequence[str]) -> None:
        missing = [q for q in dict.fromkeys(queries) if q not in vectors_of]
        if missing:
            vectors_of.update(zip(missing, asker.embedder.embed(missing)))

    def search(queries: Sequence[str], episode_id: Optional[int], k: int) -> list[ChunkHit]:
        """Vector search for each query (one embedding request) fused with keyword search."""
        embed(queries)
        vectors = [vectors_of[q] for q in queries]
        episode_ids = [episode_id] if episode_id is not None else None
        by_meaning = merge_hits([asker.index.search(v, k, episode_ids=episode_ids) for v in vectors])
        rankings = [[h.chunk_id for h in by_meaning]]
        if keyword is not None:
            chunk_ids = [c.chunk_id for c in asker.index.episode_chunks(episode_id)] if episode_id is not None else None
            rankings.append(keyword.search(" ".join(queries), k, chunk_ids))
        fused = rrf(rankings)
        return [hit for chunk_id, score in fused if (hit := asker.index.hit(chunk_id, score)) is not None]

    run = AgentRun(asker, search)
    # Later in a conversation: also search with the questions before this one. The two searches share
    # the first passages equally, so "and for a teenager?" keeps its topic and a new topic isn't drowned.
    texts = [question, in_context(question, history)] if history else [question]
    embed(texts)   # both in one request

    def first_search(episode_id: Optional[int]) -> list[ChunkHit]:
        return interleave([search([text], episode_id, top) for text in texts])

    first_hits = first_search(None)
    result = AskResult(question, question, [], None, coverage=asker.coverage)

    turns = int(s["max_turns"])
    if max_llm_calls is not None:
        turns = min(turns, int(max_llm_calls))
    turns = max(1, turns)
    has_outlines = bool(asker.outlines)
    system = build_agent_system(s, turns, has_outlines)
    tools = tool_specs(has_outlines)

    prompt = conversation_text(history)
    if history and turns > 1:   # with one turn the tools are off
        prompt = prompt.rstrip("\n") + "\n" + SEARCH_HINT
    # An episode named in the question (number, title, "the latest"): its own passages come first
    budget = int(s["first_passages"])
    searchable = asker.index.searchable_episodes
    mentioned = episode_from_conversation(question, history, searchable)
    named = [mentioned] if mentioned else episodes_in_question(question, asker.episodes, searchable)
    for episode_id, how in named:
        own = []
        intro = [c for c in asker.index.episode_chunks(episode_id)[:1] if (episode_id, c.chunk_index) not in run.shown]
        if intro:   # how the episode opens usually says what it is about
            own.append(run.add(episode_id, run.with_next(intro[0]), " (the start of the episode)"))
        own += run.present(first_search(episode_id), max(2, budget // (2 * len(named))))
        outline = asker.outlines.get(episode_id)
        prompt += (f"The question is about {run._episode_header(episode_id)} ({how}). Answer about that episode; "
                   f"read more of it with read_section{' or episode_outline' if outline else ''} if needed.\n\n")
        if outline:
            prompt += run.tool_episode_outline(episode_id) + "\n\n"
        prompt += "Passages from that episode:\n\n" + "\n\n".join(own) + "\n\n"
        budget -= len(own)
    blocks = run.present(first_hits, max(1, budget))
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
    result.answer, result.references = label_references(
        text, [_reference(run.passages[pid], asker.episodes) for pid in order])
    result.tools_used = run.tools_used
    result.queries = run.queries
    return result
