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
  transcripts, questions go to OpenAI and Google and Google's free tier may use them, the number of
  searchable episodes, and a link to the skill for Claude Pro users (`server.skill_url`);
- a message box pinned to the bottom (Enter sends, Shift+Enter is a new line) with a character
  counter and "questions left today: 7 of 10";
- every question is a new, independent search: no history is sent and the page offers no
  follow-ups (the follow-up endpoint stays in the API, unused by the page). Questions and answers
  stack in the chat so people can keep asking;
- each answer is a host message with `[n]` markers linking to its sources (episode, title, date,
  time and a Spotify link; no transcript text) and a copy button that copies the answer and its
  sources as plain text;
- a notice instead of an answer when Gemini is busy or the daily budget is used up, with the most
  relevant episodes;
- a "leave anonymous feedback" link under the message box that opens a text box; the server
  emails the text to the owner right away (see "Feedback" below);
- a typing indicator, and "the server is waking up, this can take up to a minute" when a request
  takes more than 8 seconds (Render's free plan sleeps when idle).

The show title, host name, limits and coverage are filled in by the server. Answer text is
inserted as text, never as HTML.

## API

| Method and path | Body | Returns |
| --- | --- | --- |
| `POST /api/ask` | `{"question": "..."}` | `id`, `answer` (null on fallback), `references`, `fallback`, `fallback_reason`, `questions_left`, `follow_ups_left`, `coverage` |
| `POST /api/ask/{id}/follow-up` | `{"question": "..."}` | the same fields, for the one follow-up |
| `GET /api/limits` | | `questions_left`, `questions_per_day`, `follow_ups_per_question`, `max_question_chars`, `resets_at` |
| `GET /health` | | `{"status": "ok", ...}` for Render's health check |

References hold episode number, title, date, time and Spotify link. Transcript text is never returned.

Errors are JSON `{"error": code, "message": ...}`: `400 empty_question` / `question_too_long`,
`404 not_found` (unknown id, or another browser's question), `429 daily_limit` / `follow_up_used`,
`503 unavailable` (search failed, e.g. OpenAI down; nothing is counted).

## Limits

Set in `config.yaml` under `server:`. All reset at midnight Israel time.

- 10 questions a day per user. The user is a random id in an `HttpOnly` cookie.
- 30 questions a day per IP (IPs are stored only as salted hashes; IPv6 is grouped by /64), so
  clearing cookies doesn't give unlimited questions.
- 1 follow-up per question. Follow-ups don't count as questions.
- 300 Gemini answers a day for the whole service, to stay inside the free tier. Past that,
  questions get the list of relevant episodes without a written answer (`fallback_reason: daily_budget`)
  and don't count.
- Questions up to 300 characters.
- When Gemini fails (busy, rate limit), the result lists episodes (`fallback_reason: llm_unavailable`)
  and neither the question nor the follow-up is counted.
- Answers are not cached: every question is a new search and a new Gemini call. (An earlier
  `answer_cache` table is dropped when the server starts.)

## Feedback

Render's free plan blocks outbound SMTP, so `POST /api/feedback` passes each message on over HTTPS.
The link appears on the page only when one of these is set up.

**Google Sheet + Gmail (recommended):** each message becomes a row in a Google Sheet and an email
to you from your own Gmail.

1. Create a Google Sheet (e.g. "Podcast feedback"), then Extensions > Apps Script.
2. Paste [`scripts/feedback_apps_script.gs`](../scripts/feedback_apps_script.gs) and put a long
   random string in `SECRET`.
3. Deploy > New deployment > type "Web app", Execute as "Me", Who has access "Anyone". Allow the
   permissions it asks for (sheet and sending email as you). Copy the web app URL.
4. In Render > Environment set `FEEDBACK_WEBHOOK_URL` to that URL and `FEEDBACK_WEBHOOK_SECRET`
   to the same random string. Redeploy.

After editing the script, deploy again with Manage deployments > edit > New version, so the URL
stays the same.

**Resend:** sign up at [resend.com](https://resend.com) with the address that should get the
feedback, create an API key, and set `RESEND_API_KEY` and `FEEDBACK_TO` in Render. Without your own
domain, mail comes from `onboarding@resend.dev` and goes only to the Resend account's address
(`FEEDBACK_FROM` changes the sender once a domain is verified). Used only when no webhook is set.

What is sent holds only the feedback text and the time: no IP, cookie or browser details. Each IP
address can send `feedback_per_day` messages (default 5), counted by its salted hash; a message
that fails to send doesn't count.

## The data

The index holds transcript text, so it lives in a separate private repo,
[podcast_agent_data](https://github.com/sharkybe/podcast_agent_data), with the `.db` files in Git LFS.
At build time `scripts/fetch_data.sh` clones it into `data/`, which then looks like this:

```
data/Einat Natan/
  episodes.csv
  show.json
  index/text-embedding-3-large-512d.db      # the compact copy (phase 2)
```

The server picks the smallest `.db` in `data/<show>/index/` and embeds questions with the model and size
stored in that file, so the 512-dimension copy just works. `PODCAST_DATA_DIR` (`data` in render.yaml)
may point at the show folder or at a folder holding exactly one show.

## Deploy

1. In Render: **New > Blueprint**, pick this repo. Render reads `render.yaml` and creates the web
   service and the free Postgres. It asks for:
   - `OPEN_AI_API_KEY`: your OpenAI key (question embeddings, about $0.04 per 1,000 questions)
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

Without `DATABASE_URL` the counters live in memory. Each question uses your OpenAI key (one small
embedding request) and your Gemini key.

## Tests

`pytest` runs the API and store tests offline with fakes. To also run the store tests against a
real Postgres, set `TEST_DATABASE_URL=postgresql://...` (the tests drop and recreate their tables).