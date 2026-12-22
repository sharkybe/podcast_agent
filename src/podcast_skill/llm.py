"""Text generation for the free answer path (`ask`): a small LLM interface and a Gemini client.

Only used by `ask`. The Claude skill path (SKILL.md step 4) needs none of this: there Claude
itself is the generator.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, Union

from podcast_skill.config import section

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"


class LLMError(RuntimeError):
    """The model could not be reached or gave no usable answer (rate limit, network, bad JSON)."""


@dataclass
class ToolSpec:
    """A function the model may call: name, what it does, and its arguments as a JSON schema."""
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: Optional[str] = None


@dataclass
class ModelReply:
    """One model turn: text, tool calls, or both. `raw` is the provider's own message, sent back
    as is in the next turn (Gemini 3 needs the thought signatures it carries)."""
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None


@dataclass
class ToolResults:
    """What the tools returned, one text per call, in the order of the calls."""
    results: list[tuple[ToolCall, str]]


Message = Union[str, ModelReply, ToolResults]   # str = a user message


class LLM(Protocol):
    model: str

    def generate(self, system: str, prompt: str, *, json_output: bool = False,
                 max_output_tokens: int = 2048, thinking_budget: Optional[int] = None) -> str:
        """Return the model's text reply. Raises LLMError on any failure."""
        ...

    def chat(self, system: str, history: Sequence[Message], tools: Sequence[ToolSpec], *,
             allow_tools: bool = True, max_output_tokens: int = 2048,
             thinking_budget: Optional[int] = None) -> ModelReply:
        """One turn of a conversation with tools. `allow_tools=False` makes the model answer in
        text (the tools stay declared, so earlier tool calls in the history still make sense).
        Raises LLMError on any failure."""
        ...


class GeminiLLM:
    """Gemini API through the official `google-genai` SDK (free tier works with a key from AI Studio)."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key_env: str = DEFAULT_API_KEY_ENV,
                 temperature: float = 0.2, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                 retries: int = 2, client: Any = None):
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self._api_key_env = api_key_env
        self._client = client

    def _get_client(self):
        if self._client is None:
            api_key = os.environ.get(self._api_key_env)
            if not api_key:
                raise LLMError(
                    f"Environment variable {self._api_key_env} is not set. Get a free key at "
                    f"https://aistudio.google.com/apikey and put {self._api_key_env}=... in .env"
                )
            from google import genai
            from google.genai import types

            # A timeout so a stuck call becomes an LLMError (and the episode-list fallback) instead
            # of hanging; a couple of retries for "high demand" (503) and rate limits (429).
            self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=self.retries + 1, initial_delay=1.0, max_delay=8.0,
                                                     http_status_codes=[429, 500, 502, 503, 504]),
            ))
        return self._client

    def _config(self, system: str, max_output_tokens: int, thinking_budget: Optional[int], **extra: Any):
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "temperature": self.temperature,
            "max_output_tokens": max_output_tokens,
            **extra,
        }
        if thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    def _send(self, contents: Any, config: Any) -> Any:
        from google.genai import errors

        try:
            return self._get_client().models.generate_content(model=self.model, contents=contents, config=config)
        except errors.APIError as exc:   # 429 = free-tier rate limit, 5xx = Google side
            raise LLMError(f"Gemini error {exc.code}: {exc.message}") from exc
        except Exception as exc:   # network errors and the like
            raise LLMError(f"Gemini request failed: {exc}") from exc

    def generate(self, system: str, prompt: str, *, json_output: bool = False,
                 max_output_tokens: int = 2048, thinking_budget: Optional[int] = None) -> str:
        extra = {"response_mime_type": "application/json"} if json_output else {}
        response = self._send(prompt, self._config(system, max_output_tokens, thinking_budget, **extra))
        text = response.text or ""
        if not text.strip():
            raise LLMError("Gemini returned an empty reply")
        return text

    def chat(self, system: str, history: Sequence[Message], tools: Sequence[ToolSpec], *,
             allow_tools: bool = True, max_output_tokens: int = 2048,
             thinking_budget: Optional[int] = None) -> ModelReply:
        from google.genai import types

        config = self._config(
            system, max_output_tokens, thinking_budget,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters)
                for t in tools
            ])] if tools else None,
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="AUTO" if allow_tools else "NONE")) if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = self._send(gemini_contents(history), config)
        candidates = response.candidates or []
        content = candidates[0].content if candidates else None
        parts = (content.parts or []) if content else []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [ToolCall(p.function_call.name or "", dict(p.function_call.args or {}), p.function_call.id)
                 for p in parts if p.function_call]
        if not text.strip() and not calls:
            reason = getattr(candidates[0], "finish_reason", None) if candidates else None
            raise LLMError(f"Gemini returned an empty reply{f' ({reason})' if reason else ''}")
        return ModelReply(text, calls, content)


def gemini_contents(history: Sequence[Message]) -> list[Any]:
    """Our messages as Gemini `Content`s. A model turn goes back exactly as Gemini sent it."""
    from google.genai import types

    contents = []
    for message in history:
        if isinstance(message, str):
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))
        elif isinstance(message, ModelReply):
            if message.raw is not None:
                contents.append(message.raw)
            else:
                parts = [types.Part.from_text(text=message.text)] if message.text else []
                parts += [types.Part(function_call=types.FunctionCall(name=c.name, args=c.args, id=c.id))
                          for c in message.tool_calls]
                contents.append(types.Content(role="model", parts=parts))
        elif isinstance(message, ToolResults):
            contents.append(types.Content(role="user", parts=[
                types.Part(function_response=types.FunctionResponse(   # Part.from_function_response has no id in older SDKs
                    name=call.name, response={"result": result}, id=call.id))
                for call, result in message.results
            ]))
        else:
            raise TypeError(f"Unknown message type {type(message).__name__}")
    return contents


def parse_json(text: str) -> Any:
    """Parse a JSON reply, tolerating a ```json fence around it."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model reply is not valid JSON: {text[:200]!r}") from exc


def build_llm(config: dict[str, Any], model: Optional[str] = None) -> LLM:
    cfg = section(config, "ask")
    provider = (cfg.get("llm_provider") or "gemini").lower()
    if provider != "gemini":
        raise RuntimeError(f"Unknown ask.llm_provider {provider!r}; only 'gemini' is implemented")
    model = model or cfg.get("llm_model") or DEFAULT_MODEL
    free_models = cfg.get("free_models") or []
    if free_models and model not in free_models:
        import sys

        print(f"Note: {model} is not in ask.free_models; it may need a paid Gemini key.", file=sys.stderr)
    return GeminiLLM(
        model=model,
        api_key_env=cfg.get("llm_api_key_env") or DEFAULT_API_KEY_ENV,
        temperature=float(cfg.get("temperature", 0.2)),
        timeout_seconds=float(cfg.get("timeout_seconds") or DEFAULT_TIMEOUT_SECONDS),
        retries=int(cfg.get("retries", 2)),
    )
