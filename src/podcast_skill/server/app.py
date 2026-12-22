"""The hosted answer API (build plan phase 3), for Render's free plan.

    POST /api/ask                    {"question": "..."}  -> answer + references + what is left today
    POST /api/ask/{id}/follow-up     {"question": "..."}  -> the one follow-up to that answer
    POST /api/feedback               {"text": "..."}      -> anonymous feedback, saved in the database
    GET  /admin/feedback[?format=csv]                     -> the feedback, behind FEEDBACK_ADMIN_PASSWORD
    GET  /api/limits                 -> what is left today for this browser
    GET  /health                     -> for Render's health check
    GET  /                           -> the chat page (static/index.html); it no longer offers follow-ups

Limits (all per day, reset at midnight Israel time, settings in config.yaml `server:`):
- a user (random id in a cookie) gets `questions_per_day` questions, each with
  `follow_ups_per_question` follow-ups;
- an IP address gets `questions_per_ip_per_day` questions, so clearing cookies doesn't help much;
- the whole service writes at most `answers_per_day` answers with Gemini, and makes at most
  `gemini_calls_per_day` Gemini calls (counted on the Pacific date, when Google resets the free
  tier) and `gemini_calls_per_minute` a minute (server/budget.py). Past that, questions still get
  the list of relevant episodes, without a written answer.

A question whose answer failed (Gemini busy, or the daily budget used up) doesn't count against
the user. Answers are not cached: every question is a new search.

Run locally:  python -m podcast_skill serve        (in-memory counters)
On Render:    see render.yaml                       (counters in Render's free Postgres)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import os
import re
import secrets
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from podcast_skill.ask import AskResult, Asker, Turn
from podcast_skill.config import load_config, load_dotenv, section
from podcast_skill.embeddings import DEFAULT_MODEL, Embedder, build_embedder
from podcast_skill.paths import ShowPaths, artifacts_dir
from podcast_skill.server.budget import CallGovernor, MeteredLLM
from podcast_skill.server.store import Conversation, Store, build_store

DEFAULTS: dict[str, Any] = {
    "data_dir": None,                 # show folder: episodes.csv, show.json, index/<model>[-<N>d].db
    "index_file": None,               # file in data_dir/index/ (default: the index.embedding_model one, else the smallest)
    "questions_per_day": 10,
    "follow_ups_per_question": 1,
    "questions_per_ip_per_day": 30,
    "answers_per_day": 300,           # Gemini answers for the whole service (questions + follow-ups)
    "gemini_calls_per_day": 450,      # model calls for the whole service; the free tier allows about 500
    "gemini_calls_per_minute": 14,    # the free tier allows about 15
    "gemini_timezone": "America/Los_Angeles",   # Gemini's daily limit resets at midnight Pacific
    "max_question_chars": 300,
    "timezone": "Asia/Jerusalem",
    "trust_proxy": True,              # take the client IP from X-Forwarded-For (Render sets it)
    "cookie_name": "pa_uid",
    "keep_days": 3,                   # counters and follow-up history are dropped after this
    "repo_url": "https://github.com/sharkybe/podcast_agent",   # GitHub link at the bottom of the page
    "host_name": None,                # who greets on the page; null = the feed's author (show.json)
    "feedback_per_day": 5,            # anonymous feedback messages per IP address (kept in the database)
    "max_feedback_chars": 2000,
    "podcast_url": None,              # link on the show name in the greeting; null = show.json spotify_show_url
}

NO_ANSWER = "(no answer was given)"


def server_settings(config: dict[str, Any]) -> dict[str, Any]:
    cfg = section(config, "server")
    settings = {key: cfg.get(key, default) for key, default in DEFAULTS.items()}
    if os.environ.get("PODCAST_DATA_DIR"):
        settings["data_dir"] = os.environ["PODCAST_DATA_DIR"]
    return settings


# ---------------------------------------------------------------- data folder


def _show_folders(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "episodes.csv").exists()) if root.is_dir() else []


def find_data_dir(config: dict[str, Any], data_dir: Optional[str]) -> Path:
    if data_dir:
        path = Path(data_dir).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Data folder {path} not found (server.data_dir / PODCAST_DATA_DIR)")
        path = path.resolve()
        if not (path / "episodes.csv").exists():
            # A folder of shows (e.g. the cloned data repo): descend when there is exactly one show
            shows = _show_folders(path)
            if len(shows) == 1:
                return shows[0]
        return path
    root = artifacts_dir(config)
    shows = _show_folders(root)
    if len(shows) != 1:
        raise FileNotFoundError(
            f"Set server.data_dir or PODCAST_DATA_DIR: found {len(shows)} show folders under {root}"
        )
    return shows[0]


def index_meta(db_file: Path) -> dict[str, str]:
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        return dict(conn.execute("SELECT key, value FROM meta"))
    finally:
        conn.close()


def find_index_file(data_dir: Path, name: Optional[str], preferred: Optional[str] = None) -> Path:
    """The named file; else `preferred` (the configured model's file) when it exists; else the smallest."""
    index_dir = data_dir / "index"
    if name:
        path = Path(name) if Path(name).is_absolute() else index_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Index file {path} not found")
        return path
    if preferred and (index_dir / preferred).is_file():
        return index_dir / preferred
    files = sorted(index_dir.glob("*.db"), key=lambda p: p.stat().st_size) if index_dir.is_dir() else []
    if not files:
        raise FileNotFoundError(f"No index file in {index_dir}")
    return files[0]


def embedder_for_index(config: dict[str, Any], db_file: Path) -> Embedder:
    """Questions must be embedded with the model the index was built with."""
    meta = index_meta(db_file)
    model = meta.get("model") or section(config, "index").get("embedding_model") or DEFAULT_MODEL
    if not model.startswith("@cf/") or meta.get("dimensions"):
        raise RuntimeError(
            f"{db_file.name} was built with {model}"
            + (f" at {meta['dimensions']} dimensions" if meta.get("dimensions") else "")
            + ", which is not a Cloudflare Workers AI model at its native size. "
            "Rebuild the index with `python -m podcast_skill index --rebuild`."
        )
    return build_embedder(config, model)


# ---------------------------------------------------------------- helpers


def client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def ip_key(ip: str, salt: str) -> str:
    """IPs are stored hashed. IPv6 is grouped by /64, since one home gets a whole /64."""
    try:
        addr = ipaddress.ip_address(ip)
        if addr.version == 6:
            ip = str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address)
    except ValueError:
        pass
    return hashlib.sha256(f"{salt}|{ip}".encode()).hexdigest()[:32]


class QuestionIn(BaseModel):
    question: str


class FeedbackIn(BaseModel):
    text: str


@dataclass
class Identity:
    user: str
    ip: str
    new_cookie: bool


def _error(status: int, code: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse({"error": code, "message": message, **extra}, status_code=status)


def _public(result: AskResult) -> dict[str, Any]:
    """What the page gets. The internal error text stays in the log."""
    data = result.to_dict()
    for internal in ("error", "llm_calls", "tools_used"):
        data.pop(internal, None)
    return data


PAGE_TEMPLATE = Path(__file__).with_name("static") / "index.html"


def render_home(show_title: str, settings: dict[str, Any], coverage: str, host_name: str = "",
                podcast_url: str = "") -> str:
    """The chat page: one static file with a few values filled in."""
    import html

    host = (host_name or "").strip()
    url = (podcast_url or "").strip()
    if not re.match(r"https?://", url):
        url = ""
    values = {
        "TITLE": html.escape(show_title),
        "HOST": html.escape(host),
        "PODCAST_URL": html.escape(url, quote=True),
        "MAX_FEEDBACK": str(int(settings["max_feedback_chars"])),
        "HOST_INITIAL": html.escape(host[:1] or show_title[:1] or "?"),
        "MAX_CHARS": str(int(settings["max_question_chars"])),
        "PER_DAY": str(int(settings["questions_per_day"])),
        "COVERAGE": html.escape(coverage),
        "REPO_URL": html.escape(str(settings["repo_url"]), quote=True),
    }
    page = PAGE_TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    return page


def _basic_auth_ok(header: str, password: str) -> bool:
    import base64

    if not header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:].strip()).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    given = decoded.split(":", 1)[1] if ":" in decoded else ""
    return secrets.compare_digest(given.encode(), password.encode())


def render_feedback_page(show_title: str, rows: list[tuple[str, str]]) -> str:
    import html

    items = "\n".join(f"<li><time>{html.escape(when)}</time><p>{html.escape(text)}</p></li>" for when, text in rows)
    return f"""<!doctype html>
<html lang="he" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>משוב · {html.escape(show_title)}</title>
<style>
:root {{ color-scheme:light dark; }}
body {{ font:16px/1.6 system-ui,-apple-system,"Segoe UI",Arial,sans-serif; max-width:760px; margin:0 auto; padding:24px 16px; }}
h1 {{ font-size:1.3rem; margin:0 0 4px; }} .sub {{ opacity:.7; margin:0 0 20px; }}
ul {{ list-style:none; padding:0; margin:0; }} li {{ border-top:1px solid #8884; padding:12px 0; }}
time {{ opacity:.65; font-size:.85rem; }} li p {{ margin:4px 0 0; white-space:pre-wrap; overflow-wrap:anywhere; }}
a {{ color:#3b6fd4; }}
</style></head><body>
<h1>משוב אנונימי · {html.escape(show_title)}</h1>
<p class="sub">{len(rows)} הודעות · <a href="?format=csv">הורדה כ-CSV</a> · מסד הנתונים החינמי של Render נמחק 30 יום אחרי שנוצר, אז כדאי להוריד לפני כן.</p>
<ul>
{items or "<li>עדיין אין משוב.</li>"}
</ul>
</body></html>"""


# ---------------------------------------------------------------- app


def create_app(config: Optional[dict[str, Any]] = None, *, asker: Optional[Asker] = None,
               store: Optional[Store] = None, now: Optional[Callable[[], dt.datetime]] = None,
               show_title: Optional[str] = None, host_name: Optional[str] = None,
               podcast_url: Optional[str] = None) -> FastAPI:
    """Build the app. Tests pass their own asker, store and clock; uvicorn calls it with none
    (`uvicorn --factory podcast_skill.server.app:create_app`)."""
    if config is None:
        load_dotenv()
        config = load_config()
    s = server_settings(config)
    tz = ZoneInfo(s["timezone"])
    clock = now or (lambda: dt.datetime.now(tz))

    if asker is None:
        data_dir = find_data_dir(config, s["data_dir"])
        paths = ShowPaths.at(data_dir)
        db_file = find_index_file(data_dir, s["index_file"], paths.index_file(build_embedder(config).model).name)
        asker = Asker(config, paths, embedder=embedder_for_index(config, db_file), index_file=db_file)
        if paths.show_json.exists():
            import json

            show = json.loads(paths.show_json.read_text(encoding="utf-8"))
            show_title = show_title or show.get("title")
            host_name = host_name or show.get("author")
            podcast_url = podcast_url or show.get("spotify_show_url")
        print(f"Loaded {db_file.name}: {len(asker.index.rows)} chunks; {asker.coverage}; "
              f"answers: {asker.settings['mode']} mode"
              + (f", keyword search {'on' if asker.keyword else 'off'}, {len(asker.outlines)} episode outlines"
                 if asker.settings["mode"] == "agent" else ""), file=sys.stderr)
    store = store or build_store(os.environ.get("DATABASE_URL"))
    salt = os.environ.get("IP_HASH_SALT") or "podcast-agent"
    def today() -> dt.date:
        return clock().astimezone(tz).date()

    store.cleanup(today() - dt.timedelta(days=int(s["keep_days"])))
    governor = CallGovernor(store, asker.llm.model, int(s["gemini_calls_per_day"]), int(s["gemini_calls_per_minute"]),
                            s["gemini_timezone"], now=clock)
    if not isinstance(asker.llm, MeteredLLM):
        asker.llm = MeteredLLM(asker.llm, governor)
    else:
        asker.llm.governor = governor

    app = FastAPI(title="Podcast answers", docs_url=None, redoc_url=None)
    app.state.asker, app.state.store, app.state.settings = asker, store, s

    def identify(request: Request) -> Identity:
        cookie = request.cookies.get(s["cookie_name"], "")
        new = not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", cookie)
        user = secrets.token_urlsafe(18) if new else cookie
        return Identity(user, ip_key(client_ip(request, bool(s["trust_proxy"])), salt), new)

    def finish(response: Response, who: Identity) -> Response:
        if who.new_cookie:
            response.set_cookie(s["cookie_name"], who.user, max_age=365 * 24 * 3600, httponly=True,
                                samesite="lax", secure=os.environ.get("RENDER") is not None)
        return response

    def remaining(who: Identity, day: dt.date) -> int:
        left_user = int(s["questions_per_day"]) - store.count(day, "user", who.user)
        left_ip = int(s["questions_per_ip_per_day"]) - store.count(day, "ip", who.ip)
        return max(0, min(left_user, left_ip))

    def resets_at() -> str:
        tomorrow = today() + dt.timedelta(days=1)
        return dt.datetime.combine(tomorrow, dt.time(0), tz).isoformat()

    def check_question(body: QuestionIn) -> Optional[JSONResponse]:
        question = body.question.strip()
        if not question:
            return _error(400, "empty_question", "The question is empty.")
        if len(question) > int(s["max_question_chars"]):
            return _error(400, "question_too_long", f"Questions can be up to {s['max_question_chars']} characters.",
                          max_chars=int(s["max_question_chars"]))
        return None

    def run(question: str, history: Optional[Turn], use_llm: bool) -> AskResult:
        started = time.monotonic()
        result = asker.ask(question, history, use_llm=use_llm, max_llm_calls=governor.left() if use_llm else None)
        status = "fallback: " + result.error if result.fallback else f"{len(result.references)} refs"
        tools = f", tools: {' '.join(result.tools_used)}" if result.tools_used else ""
        print(f"ask ({'follow-up' if history else 'question'}, {len(question)} chars): {status}, "
              f"{result.llm_calls} model calls{tools}, {time.monotonic() - started:.1f}s", file=sys.stderr)
        return result

    def fallback_reason(result: AskResult, use_llm: bool) -> Optional[str]:
        if not result.fallback:
            return None
        return "daily_budget" if not use_llm else "llm_unavailable"

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "chunks": len(asker.index.rows), "coverage": asker.coverage}

    home_page = render_home(show_title or "Podcast", s, asker.coverage, s["host_name"] or host_name or "",
                            s["podcast_url"] or podcast_url or "")

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse(home_page, headers={"X-Content-Type-Options": "nosniff",
                                                "Referrer-Policy": "no-referrer"})

    @app.post("/api/feedback")
    def feedback_post(body: FeedbackIn, request: Request) -> Response:
        text = body.text.strip()
        if not text:
            return _error(400, "empty_feedback", "The feedback is empty.")
        if len(text) > int(s["max_feedback_chars"]):
            return _error(400, "feedback_too_long", f"Feedback can be up to {s['max_feedback_chars']} characters.")
        day = today()
        counter = [("feedback", ip_key(client_ip(request, bool(s["trust_proxy"])), salt), int(s["feedback_per_day"]))]
        if not store.take(day, counter):
            return _error(429, "feedback_limit", "Too much feedback from here today.")
        try:
            store.add_feedback(text)
        except Exception as exc:
            store.give_back(day, counter)
            print(f"feedback failed: {exc!r}", file=sys.stderr)
            return _error(503, "unavailable", "The feedback could not be saved right now.")
        return JSONResponse({"ok": True})

    @app.get("/admin/feedback")
    def feedback_list(request: Request, format: str = "html") -> Response:
        """The owner's view of the feedback: HTTP Basic auth, any user name, FEEDBACK_ADMIN_PASSWORD."""
        password = os.environ.get("FEEDBACK_ADMIN_PASSWORD", "")
        if not password:
            return _error(404, "not_found", "Not found.")
        if not _basic_auth_ok(request.headers.get("authorization", ""), password):
            return Response("Password needed.", status_code=401, headers={"WWW-Authenticate": 'Basic realm="feedback"'})
        rows = [(when.astimezone(tz).strftime("%Y-%m-%d %H:%M"), text) for when, text in store.list_feedback()]
        headers = {"Cache-Control": "no-store", "X-Robots-Tag": "noindex"}
        if format == "csv":
            import csv
            import io

            out = io.StringIO()
            writer = csv.writer(out)
            writer.writerow(["time", "feedback"])
            writer.writerows(rows)
            return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8", headers={
                **headers, "Content-Disposition": f'attachment; filename="feedback-{today().isoformat()}.csv"'})
        return HTMLResponse(render_feedback_page(show_title or "Podcast", rows), headers=headers)

    @app.get("/api/limits")
    def limits(request: Request) -> Response:
        who = identify(request)
        day = today()
        return finish(JSONResponse({
            "questions_left": remaining(who, day),
            "questions_per_day": int(s["questions_per_day"]),
            "follow_ups_per_question": int(s["follow_ups_per_question"]),
            "max_question_chars": int(s["max_question_chars"]),
            "resets_at": resets_at(),
            "coverage": asker.coverage,
        }), who)

    @app.post("/api/ask")
    def ask(body: QuestionIn, request: Request) -> Response:
        who = identify(request)
        if (bad := check_question(body)) is not None:
            return finish(bad, who)
        question = body.question.strip()
        day = today()
        personal = [("user", who.user, int(s["questions_per_day"])),
                    ("ip", who.ip, int(s["questions_per_ip_per_day"]))]

        if not store.take(day, personal):
            return finish(_error(429, "daily_limit", "No questions left today.", questions_left=0,
                                 resets_at=resets_at()), who)
        budget = [("global", "answers", int(s["answers_per_day"]))]
        use_llm = governor.left() > 0 and store.take(day, budget)
        try:
            result = run(question, None, use_llm)
        except Exception as exc:   # embedding or index failure: nothing was answered
            store.give_back(day, personal + (budget if use_llm else []))
            print(f"ask failed: {exc!r}", file=sys.stderr)
            return finish(_error(503, "unavailable", "The service could not search right now. Try again soon."), who)
        if result.fallback:   # no written answer: the question doesn't count
            store.give_back(day, personal + (budget if use_llm else []))

        conv_id = secrets.token_urlsafe(12)
        store.save_conversation(Conversation(conv_id, who.user, result.standalone_question,
                                             result.answer or NO_ANSWER, 0), day)
        return finish(JSONResponse({
            "id": conv_id, **_public(result), "fallback_reason": fallback_reason(result, use_llm),
            "questions_left": remaining(who, day), "follow_ups_left": int(s["follow_ups_per_question"]),
        }), who)

    @app.post("/api/ask/{conv_id}/follow-up")
    def follow_up(conv_id: str, body: QuestionIn, request: Request) -> Response:
        who = identify(request)
        if (bad := check_question(body)) is not None:
            return finish(bad, who)
        conv = store.get_conversation(conv_id)
        if conv is None or conv.user != who.user:
            return finish(_error(404, "not_found", "That question was not found. Ask it again."), who)
        limit = int(s["follow_ups_per_question"])
        if not store.take_follow_up(conv_id, who.user, limit):
            return finish(_error(429, "follow_up_used", "This question has no follow-ups left."), who)
        day = today()
        budget = [("global", "answers", int(s["answers_per_day"]))]
        use_llm = governor.left() > 0 and store.take(day, budget)
        try:
            result = run(body.question.strip(), Turn(conv.question, conv.answer), use_llm)
        except Exception as exc:
            store.give_back_follow_up(conv_id)
            if use_llm:
                store.give_back(day, budget)
            print(f"follow-up failed: {exc!r}", file=sys.stderr)
            return finish(_error(503, "unavailable", "The service could not search right now. Try again soon."), who)
        if result.fallback:   # no written answer: the follow-up can be asked again
            store.give_back_follow_up(conv_id)
            if use_llm:
                store.give_back(day, budget)
        after = store.get_conversation(conv_id)
        used = after.follow_ups if after else limit
        return finish(JSONResponse({
            "id": conv_id, **_public(result), "fallback_reason": fallback_reason(result, use_llm),
            "questions_left": remaining(who, day), "follow_ups_left": max(0, limit - used),
        }), who)

    return app
