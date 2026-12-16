"""Episode outlines for agent mode: a short summary and sections with start times, per episode.

Built once, offline, from the transcripts (`python -m podcast_skill outline`), with the same Gemini
model as `ask`. One model call per episode. They go to `<show>/outlines.json`, which the hosted
service reads next to episodes.csv, so the model can see what a whole episode covers without
reading its transcript (the `episode_outline` tool).

The run is incremental and saves after every episode: run it again (e.g. the next day, when the
free tier's daily limit resets) and it continues where it stopped.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Callable, Optional

from podcast_skill import episodes_csv as csvstore
from podcast_skill.fileio import atomic_open
from podcast_skill.llm import LLM, LLMError, parse_json
from podcast_skill.passage import parse_time
from podcast_skill.paths import ShowPaths

OUTLINE_SYSTEM = """\
You outline one episode of a Hebrew parenting podcast from its automatic transcript. Lines start
with the time [m:ss] or [h:mm:ss].

Return JSON:
{"summary": "...", "sections": [{"start": "m:ss", "title": "...", "gist": "..."}]}
- "summary": 2-3 sentences in Hebrew: the episode's main question and what it concludes.
- "sections": 6 to 12 sections in order, covering the whole episode. "start" is the time of the
  line where the section begins, copied from the transcript. "title" is a short Hebrew title (up to
  8 words). "gist" is one Hebrew sentence on what is said there: the ideas and advice, not who says it.
- The transcript is automatic: names may be misspelled. Do not guess corrections.
- Skip ads and sponsor reads; do not make them sections."""

DEFAULT_PAUSE_SECONDS = 8.0     # a whole transcript is ~20-30k tokens: about 8 a minute fits 250k tokens a minute
MAX_TRANSCRIPT_CHARS = 200_000


def outlines_path(paths: ShowPaths):
    return paths.root / "outlines.json"


def _clean(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
        raise LLMError("Outline is not a JSON object with sections")
    sections = []
    for section in data["sections"]:
        if not isinstance(section, dict):
            continue
        try:
            parse_time(str(section.get("start", "")))
        except ValueError:
            continue
        sections.append({key: str(section.get(key, "")).strip() for key in ("start", "title", "gist")})
    if not sections:
        raise LLMError("Outline has no sections with a valid start time")
    return {"summary": str(data.get("summary", "")).strip(), "sections": sections}


def build_outlines(paths: ShowPaths, llm: LLM, limit: Optional[int] = None, only_ids: Optional[list[int]] = None,
                   redo: bool = False, pause: float = DEFAULT_PAUSE_SECONDS,
                   sleep: Callable[[float], None] = time.sleep) -> dict[str, int]:
    out = outlines_path(paths)
    store: dict[str, Any] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    store.setdefault("episodes", {})
    store["model"] = llm.model
    episodes = [e for e in csvstore.read_episodes(paths.episodes_csv)
                if e.status == csvstore.DONE and e.transcript_path and (paths.root / e.transcript_path).exists()]
    if only_ids:
        episodes = [e for e in episodes if e.id in set(only_ids)]
    todo = [e for e in episodes if redo or str(e.id) not in store["episodes"]]
    if limit is not None:
        todo = todo[:limit]
    counts = {"written": 0, "failed": 0, "already": len(episodes) - len(todo) if not redo else 0}
    for n, episode in enumerate(todo):
        if n:
            sleep(pause)
        transcript = (paths.root / episode.transcript_path).read_text(encoding="utf-8")[:MAX_TRANSCRIPT_CHARS]
        prompt = f"Episode: {episode.title} ({episode.pub_date})\n\nTranscript:\n{transcript}"
        try:
            outline = _clean(parse_json(llm.generate(OUTLINE_SYSTEM, prompt, json_output=True, max_output_tokens=4096)))
        except LLMError as exc:
            counts["failed"] += 1
            print(f"#{episode.id}: {exc}", file=sys.stderr)
            if "429" in str(exc):
                print("Rate limit reached: stopping. Run again later to continue.", file=sys.stderr)
                break
            continue
        store["episodes"][str(episode.id)] = outline
        with atomic_open(out, encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=1)
        counts["written"] += 1
        print(f"#{episode.id} {episode.title}: {len(outline['sections'])} sections", file=sys.stderr)
    return counts
