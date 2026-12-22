# Hosting the answer API on Render (build plan phase 3)

The `ask` pipeline behind a small HTTP API and one web page, on Render's free plan, with counters in
Render's free Postgres.

## The page (phase 4, chat layout)

`GET /` serves `src/podcast_skill/server/static/index.html`: one right-to-left page with a light
and dark theme and no build step or outside scripts. It looks like a chat with the podcast host:

- a header with the show title and the host's name (`server.host_name`, or the feed's author from
  `show.json` when that is null);
- an opening message: "Hi, this is <host>'s virtual bot. You probably know my podcast <show>
  (linked to `server.podcast_url`, or the Spotify show page from `show.json`). This chat is for
  asking me about anything that came up in the episodes...", followed by a small note: answers are written automatically by Gemini from automatic
  transcripts, questions go to Cloudflare and Google and Google's free tier may use them, the number of
  searchable episodes, and a link to the skill for Claude Pro users (`server.skill_url`);
- a message box pinned to the bottom (Enter sends, Shift+Enter is a new line) with a character
  counter and "questions left today: 7 of 10";
- a running conversation: each message is answered with the ones before it in mind ("and for a
  teenager?", "tell me more about that episode"). "New conversation" in the header starts over, and
  so does reloading the page;
- each answer is a host message whose markers are episode numbers, `[34]`, or `[34A]` and `[34B]` for two
  moments of one episode. They link to its sources (title, date, time and a Spotify link that opens at
  that time; no transcript text) and a copy button that copies the answer and its
  sources as plain text;
- a notice instead of an answer when Gemini is busy or the daily budget is used up, with the most
  relevant episodes;
- a "leave anonymous feedback" link under the message box that opens a text box; the server
  saves the text in its database (see "Feedback" below);
- a typing indicator, and "the server is waking up, this can take up to a minute" when a request
  takes more than 8 seconds (Render's free plan sleeps when idle).

The show title, host name, limits and coverage are filled in by the server. Answer text is
inserted as text, never as HTML.

## API

| Method and path | Body | Returns |
| --- | --- | --- |
| `POST /api/ask` | `{"question": "...", "conversation_id": "..."}` | `conversation_id`, `answer` (null on fallback), `references`, `fallback`, `fallback_reason`, `questions_left`, `coverage` |
| `GET /api/limits` | | `questions_left`, `questions_per_day`, `max_question_chars`, `resets_at` |
| `GET /health` | | `{"status": "ok", ...}` for Render's health check |

To continue a conversation, send back the `conversation_id` of the last answer. Without one, or with one
that has expired or belongs to another browser, the question starts a new conversation and the answer
has a new id. The server keeps each question and answer for `keep_days` (3) and gives the model the last 6
(`ask.history_turns`). Every question is still a new search, run both on its own words and together
with the two questions before it.

References hold a label (the marker in the answer), episode number, title, date, time and a Spotify link
to that time (`?t=<seconds>`). Transcript text is never returned.

Errors are JSON `{"error": code, "message": ...}`: `400 empty_question` / `question_too_long`,
`429 daily_limit`,
`503 unavailable` (search failed, e.g. Cloudflare down; nothing is counted).

## Limits

Set in `config.yaml` under `server:`. All reset at midnight Israel time, except the Gemini call count (midnight Pacific).

- 10 questions a day per user. Every message in a conversation is one. The user is a random id in an `HttpOnly` cookie.
- 30 questions a day per IP (IPs are stored only as salted hashes; IPv6 is grouped by /64), so
  clearing cookies doesn't give unlimited questions.
- 300 Gemini answers a day for the whole service, and 450 Gemini calls (`gemini_calls_per_day`):
  an answer takes 1 to 3 calls in agent mode, 2 in pipeline mode. The calls are counted on the
  Pacific date, because Google's free-tier day resets at midnight Pacific (10:00 in Israel). Past
  either limit, questions get the list of relevant episodes without a written answer
  (`fallback_reason: daily_budget`) and don't count. With one call left, the answer is written
  without tools (agent mode) or without the query step (pipeline mode).
- At most 14 Gemini calls a minute (`gemini_calls_per_minute`; the free tier allows about 15). A call
  past it waits up to 8 seconds for a free slot, else the answer falls back to the episode list.
- Questions up to 300 characters.
- When Gemini fails (busy, rate limit), the result lists episodes (`fallback_reason: llm_unavailable`)
  and the question is not counted.
- Answers are not cached: every question is a new search and a new Gemini call. (An earlier
  `answer_cache` table is dropped when the server starts.)

## Feedback

The "leave anonymous feedback" link opens a text box. `POST /api/feedback` saves the text and the
time in the `feedback` table, and nothing else: no IP, cookie or browser details. Each IP address
can send `feedback_per_day` messages (default 5), counted by its salted hash. Feedback is never
deleted by the daily cleanup.

To read it, set `FEEDBACK_ADMIN_PASSWORD` in Render > Environment, then open
`https://<your-service>.onrender.com/admin/feedback`. The browser asks for a user name (anything)
and that password. The page lists the messages, newest first, with a CSV download
(`/admin/feedback?format=csv`, opens in Excel with Hebrew intact). Without the variable the page
answers 404.

Render's free Postgres expires 30 days after it is created, and the feedback goes with it, so
download the CSV before then.

## The data

The index holds transcript text, so it lives in a separate private repo,
[podcast_agent_data](https://github.com/sharkybe/podcast_agent_data), with the `.db` files in Git LFS.
At build time `scripts/fetch_data.sh` clones it into `data/`, which then looks like this:

```
data/Einat Natan/
  episodes.csv
  show.json
  index/bge-m3.db                           # built with `index` (Cloudflare Workers AI bge-m3)
  index/bge-m3.db.fts                       # keyword index, made by fetch_data.sh (not in the data repo)
  outlines.json                             # optional: episode outlines from `outline` (agent mode)
```

`fetch_data.sh` builds the keyword index next to the vector index at build time (`python -m
podcast_skill.keyword <index.db>`); if that fails, the server builds it when it starts. It is a
SQLite FTS5 index with the trigram tokenizer, kept on disk, so it adds almost no RAM.

The server uses the index of `index.embedding_model` (`bge-m3.db`) when it is there, else the smallest
`.db` in `data/<show>/index/`, and embeds questions with the model stored in that file. An index built
with another provider (e.g. the old OpenAI files) is refused at startup with a message to rebuild it. `PODCAST_DATA_DIR` (`data` in render.yaml)
may point at the show folder or at a folder holding exactly one show.

## Deploy

1. In Render: **New > Blueprint**, pick this repo. Render reads `render.yaml` and creates the web
   service and the free Postgres. It asks for:
   - `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`: a free Cloudflare account and an API token
     with the **Workers AI** permission (question embeddings with bge-m3; the free plan's 10,000
     neurons a day cover about 9M tokens, far more than the daily question limit uses)
   - `GEMINI_API_KEY`: the free AI Studio key
   - `GITHUB_TOKEN`: a fine-grained GitHub token (Settings > Developer settings > Fine-grained tokens)
     with access to `podcast_agent_data` only and the permission **Contents: Read-only**. The build
     clones the data with it.

   For a service created before `GITHUB_TOKEN` was in render.yaml, add it by hand under
   **Environment** in the service's settings.
2. Open `https://<service>.onrender.com/health`. The first request after 15 idle minutes takes
   about a minute while the free instance wakes up.

Render's free Postgres expires after 30 days. Create a new one, point `DATABASE_URL` at it, and
redeploy: the app creates its tables on startup. Counters only matter for the current day, so
nothing important is lost.

To update the data, push commits to [podcast_agent_data](https://github.com/sharkybe/podcast_agent_data),
then **Manual Deploy > Deploy latest commit** on Render (every build clones the data afresh).

GitHub's free plan includes 1 GB of LFS download a month, and every build downloads the `.db` files
once. If a build fails with "still a Git LFS pointer", that quota is the likely cause.

## Run locally

```
.venv/bin/pip install -r requirements-server.txt
PYTHONPATH=src .venv/bin/python -m podcast_skill serve            # open http://127.0.0.1:8000
curl -s -X POST localhost:8000/api/ask -H 'content-type: application/json' -d '{"question": "באילו פרקים מדברים על אוכל?"}'
```

Without `DATABASE_URL` the counters live in memory. Each question uses your Cloudflare token (one small
embedding request) and your Gemini key.

## Tests

`pytest` runs the API and store tests offline with fakes. To also run the store tests against a
real Postgres, set `TEST_DATABASE_URL=postgresql://...` (the tests drop and recreate their tables).