# Podcast skill: plan and current state

Goal: turn a podcast into something you can ask questions about ("in which episode do they talk about parenthood?"). A Claude Code skill (`SKILL.md` + scripts) with four steps, one module per step, one `config.yaml`, outputs in `artifacts/<show-slug>/`.

## Status

| Step | State | Module |
|---|---|---|
| 1. discover | done | `src/podcast_skill/discover.py` |
| 2. transcribe | done (Spotify only) | `src/podcast_skill/transcribe.py`, `providers/spotify.py` |
| 3. index + search | done; 149 episodes indexed with `text-embedding-3-large` (12,278 chunks) | `src/podcast_skill/index.py`, `chunking.py`, `embeddings.py`, `passage.py` |
| 4. Q&A | done as skill instructions (Claude Code is the generator); not yet evaluated on a real question set | `SKILL.md` step 4, commands `search`, `passage`, `status` |

Nothing is committed yet for the refactor: all changes are staged in git.

## Step 1: discover
- Input: a Spotify show link or a show name.
- Link: show name read from Spotify oEmbed. Name: searched in Apple's podcast directory (iTunes Search API, no key).
- **The user must confirm the right show.** `discover` prints candidates and exits with code 2 (`CONFIRMATION NEEDED`); re-run with `--pick N`. Same for the Spotify show (`--spotify-pick N`) when only a name was given.
- Episodes come from the RSS feed (stdlib XML): title, date, duration, audio URL, episode number, optional `<podcast:transcript>` URL.
- Writes `artifacts/<show>/episodes.csv` and `show.json`. `id` = chronological index (1 = oldest), stable across re-runs; progress (status, spotify_url) is preserved on re-run.
- Episodes are linked to Spotify episode URLs by scraping the Spotify show page and matching by title, then by episode number (ambiguous numbers are not guessed).
- Flags: `--no-spotify` (skip linking), `--feed-url` (skip search).

## Step 2: transcribe
- Spotify only. Statuses in `episodes.csv`: `pending` -> `done` | `unavailable` (no transcript, or episode not linked) | `failed` (error, retried next run).
- Flags: `--limit N`, `--episode ID` (repeatable, ignores status), `--retry-unavailable`.
- Transcript file: `artifacts/<show>/transcripts/<id>.txt`. The first line of each speaker turn starts with `[m:ss]`; other lines in the turn have no timestamp. No speaker labels (see below).
- Providers are pluggable (`transcribe.providers` in `config.yaml`, `providers/__init__.py` protocol). A speech-to-text provider can be added later without changing the CSV or CLI.
- Debug: when a transcript is not found, a screenshot and the page HTML are saved to `artifacts/<show>/debug/<id>.{png,html,txt}`.
- Login: persistent Chrome profile in `.browser_profile/` (gitignored), so Spotify login is needed once.

## Things learned about Spotify (read before touching the scraper)
- CSS class names are hashed and change between releases (`e-10310-...` -> `e-101040-...`). Use stable ids/attributes: `#transcript-panel`, `[data-testid='transcript-tab']`.
- The transcript tab is a `<button>`, not an `<a>`. Click it via `... >> visible=true` (hidden copies may exist) and verify `#transcript-panel` appeared.
- Transcript rows are lazily rendered: all rows exist but only those near the viewport have text. `collect_transcript_lines` scrolls to the first empty row and waits (`wait_for_function`) until it fills, no fixed sleeps. `slow_mo` (100 ms) adds delay to every Playwright call.
- Spotify's Hebrew speaker label is the literal `דובר או דוברת מס {0}`: the speaker number is never filled in, so speaker 0 vs 1 cannot be read from the page. A header (timestamp + label) appears only where the speaker changes.
- Early episodes (2018) of the test show may have no transcript on Spotify.

## Step 3: index + search
- `index`: every `done` transcript -> chunks of ~400 tokens (80 overlap) built from whole speaker turns, `[m:ss]` stripped from the text and kept as `t_start`/`t_end` columns -> bge-m3 embeddings (Cloudflare Workers AI; OpenAI `text-embedding-3-large` until 2026-12) -> SQLite `artifacts/<show>/index/<model>.db`.
- One index file per embedding model (named after the last part of the model id), so `--model` builds a separate test index and never touches the main one. Default is `@cf/baai/bge-m3` (`bge-m3.db`).
- Incremental: per-episode hash of transcript + chunk settings; changed episodes are re-embedded, episodes no longer `done` are removed, one transaction per episode so an interrupted run resumes.
- `search`: exact brute force (all vectors in one numpy matrix, dot product; no FAISS, no vector DB). Retrieves the `top_chunks` best passages (default 30) and groups them by episode: ranked episodes, each with passages in episode order. `--json` gives full text for the agent.
- Vector search only (no BM25/FTS5): questions are broad and topical ("which episodes discuss eating disorders and what behaviours do they describe").
- Credentials: the variables named by `index.account_id_env` and `index.api_token_env` (`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`), read from the environment or from `.env` (gitignored, loaded by `load_dotenv` in the CLI; real env vars win). Never stored in `config.yaml`. VS Code launch configs also pass `.env` via `envFile`.
- Measured on the real transcripts: 149 episodes = 4.36M tokens, 12.3k chunks (median 356 tokens, max 498). 200 episodes ~ 5.8M tokens, ~16k chunks, ~$0.75 with `3-large`; index ~200 MB at 3072 dims (set `index.dimensions: 1024` to shrink it).
- Local embedding models were considered (`bge-m3`, `multilingual-e5-large`): free and private but need torch (~2 GB), possibly a newer Python than the system 3.9, and are slower. `ivrit-ai` on Hugging Face only publishes speech models (Whisper, pyannote diarization), no embeddings. Another embedder can be added in `embeddings.py` (protocol `Embedder`).

## Decisions
- No `stepN_` prefixes in file names; single `config.yaml` with a section per step.
- Old `transcripts/show/*` outputs from the previous version were discarded; everything is regenerated.
- The Gmail agent code was deleted. The old RAG prototype (`src/rag_agent.py`, `config_podcast.yaml`, FAISS) was deleted when step 3 was rewritten.
- Speaker labels: user chose to keep transcripts without them. Real speaker IDs would need audio diarization (e.g. AssemblyAI, pyannote) as a separate provider, not planned yet.
- Hebrew in terminals: VS Code's terminal has no right-to-left support, so the CLI wraps stdout (`terminal.py`, `python-bidi<0.5`) and reorders Hebrew lines to visual order, wrapped to the terminal width first. Only when stdout is an interactive terminal and not for `--json`; files and the index keep logical order. Switch off with `display.fix_rtl: false`.
- Python 3.9 system interpreter: use `.venv` (`pyyaml`, `playwright`, `pytest`).

## Open for later
- **Step 3 (index), still to do:** run it on the real show with the OpenAI key and judge the results on ~10 real questions (compare `3-large` vs `3-small`; check chunk size and `top_chunks`; decide whether a `min_score` cut-off is useful). Add a `get_passage(episode, t_start, t_end)` helper for step 4. Multi-show search is not supported (one index per show).
- **Step 4 (Q&A), decided: option 1.** Claude Code does the answering by following `SKILL.md`: several `search --json` calls with different Hebrew phrasings, `passage` to widen context, then a synthesised answer in the user's language citing `#id title (date) [m:ss]`, with coverage caveats (`status`). This needs Claude Code access (Pro/Max/Team subscription or Anthropic API key) plus the OpenAI key for embedding each query. A standalone `ask` command that calls an LLM API directly (option 2) is possible later on top of the same `search`.
- **Coverage is the main limit:** 252 episodes, only 149 have transcripts, 103 are `unavailable` (mostly the oldest). The local `ivrit` Whisper provider (`transcribe`) is the way to fill them; run `index` afterwards.
- Smoke test of the workflow (3 Hebrew searches about eating disorders, then `passage` on the best hit) found the right places (#204 at 38:09-51:57, plus mentions in #16, #151, #108, #199). Scores sit in a narrow band (about 0.40-0.52) and off-topic hits appear among real ones, so relevance has to be judged by reading the text. A real question set is still needed to tune `top_chunks`/chunk size and to compare `3-small`.
- **Other transcript sources** for `unavailable` episodes: speech-to-text on the RSS audio (OpenAI Whisper API ~ $0.006/min, local `faster-whisper` incl. Hebrew fine-tunes, or hosted STT with diarization).

## Run and test
```
export PYTHONPATH=src
.venv/bin/python -m podcast_skill discover "<name or Spotify link>"      # then re-run with --pick N
.venv/bin/python -m podcast_skill transcribe --limit 2
# put CLOUDFLARE_ACCOUNT_ID=... and CLOUDFLARE_API_TOKEN=... in .env (gitignored)
.venv/bin/python -m podcast_skill index                                  # --rebuild to embed everything again
.venv/bin/python -m podcast_skill search "in which episodes do they talk about food?"
.venv/bin/python -m pytest                                               # offline, 72 tests
```
VS Code debug configs for each step are in `.vscode/launch.json`. Agent-facing instructions: `SKILL.md`.
