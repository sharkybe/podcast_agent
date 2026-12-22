"""Keep the hosted service inside Gemini's free tier, counted in model calls.

The free tier limits calls per minute and per day, per Google Cloud project. The daily count resets
at midnight Pacific time, not Israel time, so it is counted on the Pacific date here. Every Gemini
call the server makes goes through `MeteredLLM`, which asks `CallGovernor` first:

- per minute: when `per_minute` calls were made in the last 60 seconds, wait for a free slot (up
  to `max_wait` seconds), else refuse;
- per day: when `per_day` calls were made today (shared through the store, so it survives restarts),
  refuse.

A refused call raises LLMError, which the answer path already handles (the episode-list fallback).
`left()` tells the answer path how many calls it may plan for (agent mode offers no tools when only
one is left).
"""
from __future__ import annotations

import collections
import datetime as dt
import threading
import time
from typing import Any, Callable, Optional, Sequence
from zoneinfo import ZoneInfo

from podcast_skill.llm import LLM, LLMError, Message, ModelReply, ToolSpec
from podcast_skill.server.store import Store

KIND = "gemini_calls"


class CallGovernor:
    def __init__(self, store: Store, model: str, per_day: int, per_minute: int,
                 timezone: str = "America/Los_Angeles", now: Optional[Callable[[], dt.datetime]] = None,
                 monotonic: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 max_wait: float = 8.0):
        self.store = store
        self.model = model
        self.per_day = int(per_day)
        self.per_minute = int(per_minute)
        self.tz = ZoneInfo(timezone)
        self._now = now or (lambda: dt.datetime.now(dt.timezone.utc))
        self._monotonic = monotonic
        self._sleep = sleep
        self.max_wait = max_wait
        self._recent: collections.deque[float] = collections.deque()
        self._lock = threading.Lock()

    def day(self) -> dt.date:
        return self._now().astimezone(self.tz).date()

    def left(self) -> int:
        """Calls left today."""
        return max(0, self.per_day - self.store.count(self.day(), KIND, self.model))

    def _minute_slot(self) -> None:
        while True:
            with self._lock:
                now = self._monotonic()
                while self._recent and now - self._recent[0] >= 60:
                    self._recent.popleft()
                if len(self._recent) < self.per_minute:
                    self._recent.append(now)
                    return
                wait = 60 - (now - self._recent[0])
            if wait > self.max_wait:
                raise LLMError(f"Gemini per-minute limit ({self.per_minute}) reached")
            self._sleep(wait + 0.05)

    def acquire(self) -> None:
        """Take one call from today's and this minute's budget, or raise LLMError."""
        if not self.store.take(self.day(), [(KIND, self.model, self.per_day)]):
            raise LLMError(f"Gemini daily limit ({self.per_day} calls) reached")
        try:
            self._minute_slot()
        except LLMError:
            self.store.give_back(self.day(), [(KIND, self.model, self.per_day)])
            raise


class MeteredLLM:
    """An LLM whose every call is counted by a CallGovernor first."""

    def __init__(self, llm: LLM, governor: CallGovernor):
        self.inner = llm
        self.governor = governor

    @property
    def model(self) -> str:
        return self.inner.model

    def generate(self, system: str, prompt: str, **kwargs: Any) -> str:
        self.governor.acquire()
        return self.inner.generate(system, prompt, **kwargs)

    def chat(self, system: str, history: Sequence[Message], tools: Sequence[ToolSpec], **kwargs: Any) -> ModelReply:
        self.governor.acquire()
        return self.inner.chat(system, history, tools, **kwargs)
