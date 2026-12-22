# Detailed architecture

The full pipeline, from a podcast's feed to an answer on the chat page. For a short version, see the [README](../README.md).

[![Detailed architecture: getting transcripts, chunking and indexing, answering a question on the website, and the commands that use the same index](images/architecture.png)](images/architecture.png)

Click the image to open it at full size. Grey is a step in this repo's code, yellow is stored data, and blue is an outside service. Numbers on this page are the defaults in [`config.yaml`](../config.yaml).

**On this page:** [Overview](#overview) · [Quick start](#quick-start) · [1. Transcripts](#1-get-the-transcripts) · [2. Index](#2-chunk-and-index) · [3. Answers](#3-answer-a-question) · [Without the website](#the-same-index-without-the-website) · [Commands](#commands) · [Configuration](#configuration) · [Hosting](#hosting) · [Extending it](#extending-it)

## Overview

| Step | Command | What it does |
|---|---|---|
| 1. **discover** | `podcast_skill discover "<name or link>"` | Finds the show, lists its episodes from RSS, links them to Spotify |
| 2. **transcribe** | `podcast_skill transcribe` | Gets transcripts from Spotify, with a local Whisper fallback |
| 3. **index** | `podcast_skill index` | Splits transcripts into chunks, embeds them, stores them in SQLite |
| 4. **ask** | `podcast_skill ask "<question>"`, or the chat page | Finds the best passages and writes an answer with references |

Steps 1 to 3 run on your computer. Outputs go to `artifacts/<show-slug>/`.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/playwright install chromium     # only needed if Chrome is not installed
export PYTHONPATH=src

# Step 1: find the show and list episodes
.venv/bin/python -m podcast_skill discover "show name"   # then re-run with --pick N

# Step 2: get transcripts (Spotify; for the ivrit.ai fallback also install requirements-ivrit.txt)
.venv/bin/python -m podcast_skill transcribe --limit 2

# Step 3: embed transcripts (needs a free Cloudflare account, see "Embed" below)
# put CLOUDFLARE_ACCOUNT_ID=... and CLOUDFLARE_API_TOKEN=... in .env (gitignored)
.venv/bin/python -m podcast_skill index

# Step 4: search, or ask for a written answer
.venv/bin/python -m podcast_skill search "in which episodes do they talk about food?"
.venv/bin/python -m podcast_skill ask "your question"    # needs GEMINI_API_KEY in .env
.venv/bin/python -m podcast_skill status                 # check coverage

# Tests (offline)
.venv/bin/python -m pytest
```

## 1. Get the transcripts

| Step | What happens | Code |
|---|---|---|
| Discover | Finds the show with iTunes search, reads its RSS feed, and matches episodes to Spotify. Writes `episodes.csv`, one row per episode. | [`discover.py`](../src/podcast_skill/discover.py) |
| Spotify transcript | Tried first. Reads the transcript from the episode page in a logged-in browser. | [`providers/spotify.py`](../src/podcast_skill/providers/spotify.py) |
| ivrit.ai Whisper | Used when Spotify gives no transcript. Downloads the MP3 and transcribes it locally in Hebrew. | [`providers/ivrit.py`](../src/podcast_skill/providers/ivrit.py) |
| Save | Writes `transcripts/<id>.txt` with `[m:ss]` times and no speaker names, and updates the episode's status. | [`transcribe.py`](../src/podcast_skill/transcribe.py) |

A re-run skips finished episodes and tries failed ones again.

## 2. Chunk and index

### Chunk

Code: [`chunking.py`](../src/podcast_skill/chunking.py)

- Chunks are about 400 tokens (`index.chunk_tokens`) and are built from **whole speaker turns**. A turn longer than a whole chunk is split between its lines.
- Each chunk keeps its position in the episode (`t_start`, `t_end` in seconds). Timestamps are removed from the text, because they add noise to embeddings, and kept as metadata for citations.
- Up to 80 tokens (`index.overlap_tokens`) from the end of each chunk are repeated at the start of the next, so an idea isn't lost at a boundary.

The chunk size was tested on Hebrew questions: see the [experiment](experiments/2026-11-23-chunk-size-hebrew.md).

### Embed

Code: [`embeddings.py`](../src/podcast_skill/embeddings.py)

[Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/models/bge-m3/) runs **BAAI's bge-m3**, a multilingual model, and returns 1,024 numbers per chunk. Vectors are L2-normalized, so a dot product equals cosine similarity. Questions are embedded the same way.

Workers AI's free plan includes 10,000 neurons a day (about 9M bge-m3 tokens). Past that, calls fail until the daily reset unless the account is on the paid plan ($0.012 per 1M tokens). To set it up, create a free Cloudflare account and an API token with the **Workers AI** permission, and put `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env`.

### Store

Code: [`index.py`](../src/podcast_skill/index.py)

Each show and model gets one SQLite file, `artifacts/<show>/index/<model>.db`:

```sql
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    t_start INTEGER NOT NULL,   -- seconds: start of the chunk in the episode
    t_end INTEGER NOT NULL,     -- seconds: start of its last turn
    text TEXT NOT NULL,         -- chunk text (timestamps stripped)
    embedding BLOB NOT NULL     -- raw float32 bytes
);
```

There is no vector database. All vectors are loaded into one NumPy matrix and compared exactly, which takes milliseconds for tens of thousands of chunks.

Indexing is incremental:

- Each episode has a content hash (transcript and chunk settings). Only new or changed episodes are embedded again.
- Episodes that no longer have a transcript are removed from the index.
- Each episode is one transaction, so an interrupted run resumes at the next episode.

### Publish

You push the index to the private data repo. Each Render build downloads it with [`fetch_data.sh`](../scripts/fetch_data.sh) and builds the word index next to it.

## 3. Answer a question

The website runs on Render and loads the vectors into memory when it starts. `ask.mode` is `agent` by default: search first, then let Gemini look further if it needs to.

| Step | What happens | Code |
|---|---|---|
| Question | The chat page sends the question, up to 300 characters. | [`static/index.html`](../src/podcast_skill/server/static/index.html) |
| Check daily limits | 10 questions per person and 30 per IP address. For the whole service, 300 written answers and 450 Gemini calls. Counters are in Postgres. | [`server/app.py`](../src/podcast_skill/server/app.py), [`server/budget.py`](../src/podcast_skill/server/budget.py), [`server/store.py`](../src/podcast_skill/server/store.py) |
| Embed | The question is turned into a vector with the same model as the index. | [`embeddings.py`](../src/podcast_skill/embeddings.py) |
| Search two ways | By meaning (vectors) and by words (a SQLite FTS5 index, good for names and rare words). The two rankings are combined. | [`index.py`](../src/podcast_skill/index.py), [`keyword.py`](../src/podcast_skill/keyword.py) |
| Named episode? | If the question names an episode by number or title, asks for the latest, or means one from the conversation ("that episode"), that episode's passages go first. | [`agent.py`](../src/podcast_skill/agent.py) |
| Pick passages | Takes the best 8, each with the chunk that follows it. | [`agent.py`](../src/podcast_skill/agent.py) |
| Answer | Gemini is told to answer only from what it was shown, in the host's style, and to mark its sources. | [`agent.py`](../src/podcast_skill/agent.py), [`einat_style.md`](../persona/einat_style.md) |
| Link sources | Turns each mark into its episode number (`[34]`, or `[34A]` and `[34B]` for two moments of one episode), with the date, time and a Spotify link that opens at that time. The transcript text itself is never sent to the page. | [`agent.py`](../src/podcast_skill/agent.py) |

### Conversations

The chat page sends the conversation's id with each question. The server keeps the questions and answers in Postgres for 3 days and shows Gemini the last 6 (`ask.history_turns`). The first search runs on the new question alone and again together with the two questions before it, and each gets half of the first passages. Every message counts as one of the day's questions.

### Tools Gemini can call

If the first passages aren't enough, Gemini can ask for more before it answers:

- `search_transcripts`: up to 3 Hebrew phrasings in one call, optionally inside one episode
- `read_around`: the chunks before and after a passage
- `read_section`: a stretch of an episode by time
- `episode_outline`: an episode's summary and sections (only when `outlines.json` exists)
- `find_episodes`: episodes by title words, number, dates, or the latest ones

Only `search_transcripts` calls an outside service, for one embedding request. A question uses at most 3 Gemini calls (`ask.max_turns`), and tools are off on the last one so that it has to answer.

### When there is no written answer

If Gemini fails or the service's daily limit is used up, the page lists the 5 most relevant episodes instead, and the question doesn't count against the listener's limit.

### Pipeline mode

`ask.mode: pipeline` is the older, fixed flow: Gemini writes 3 search phrases, they are searched by meaning, and Gemini answers from the best 15 passages. It normally takes 2 calls. [`compare_answer_modes.py`](../scripts/compare_answer_modes.py) runs the same questions in both modes:

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_answer_modes.py --data-dir "<show folder>" "question" ...
```

### Episode outlines

`outline` writes `artifacts/<show>/outlines.json` with one Gemini call per episode, and continues where it stopped. The free tier allows about 500 calls a day, so run it in batches (`--limit`, default 100), ideally with a key from a separate Google Cloud project so that it doesn't use up the live site's calls. To use it on the server, copy the file into the data repo's show folder.

## The same index without the website

### Search

`search` embeds your phrase and lists the 30 closest passages (`index.top_chunks` or `-k`), grouped by episode. It searches by meaning only. `report` saves the results as an HTML page.

Scores are cosine similarity, typically 0.4 to 0.5 for relevant passages. They aren't percentages: a high score can still be off-topic, and there are always results even when the topic never came up. Judge relevance by reading the text.

### Ask with Claude

Claude Code can answer questions by following [`SKILL.md`](../SKILL.md). It runs several searches with different wordings, reads around the hits with `passage`, drops what isn't relevant, and writes an answer that cites episode, date and time.

### Ask with Gemini

`ask` runs the same steps as part 3 in the terminal, without the daily limits. Put a [free Gemini key](https://aistudio.google.com/apikey) in `.env` as `GEMINI_API_KEY`.

| | Claude with `SKILL.md` | `ask` with Gemini |
|---|---|---|
| **Needs** | Claude Code access | A free Gemini API key |
| **Works as** | An interactive agent | A single command |
| **Searching** | As many searches as it needs | One search, then up to 2 rounds of tools |
| **Best for** | Exploring, complex questions | Scripts and batches |

## Commands

Run each as `.venv/bin/python -m podcast_skill <command>`.

| Command | Description |
|---|---|
| `discover "<name or link>"` | Find a show and list its episodes. Re-run with `--pick N`. |
| `transcribe [--show SLUG]` | Get transcripts. |
| `index [--show SLUG]` | Embed transcripts into the SQLite index. |
| `status [--show SLUG]` | Show how many episodes are done, unavailable or failed. |
| `search "<query>" [--json]` | Search by meaning, grouped by episode. `--json` gives the full text. |
| `passage EPISODE --from T [--to T]` | Read a transcript around a time. |
| `report [questions...]` | Run questions as searches and write an HTML page. |
| `ask "<question>" [--mode agent\|pipeline]` | Answer with Gemini, with references. |
| `outline [--limit N]` | Write episode outlines for agent mode. |
| `serve` | Run the website locally at http://127.0.0.1:8000. |

## Configuration

Settings are in [`config.yaml`](../config.yaml), one section per step, with a comment on each. The main ones:

- **`paths.artifacts_dir`**: output folder (`artifacts/`)
- **`discover.search_country`**: iTunes country code
- **`transcribe.providers`**: transcript sources, in order (`[spotify, ivrit]`)
- **`index.embedding_model`**: Workers AI model (`@cf/baai/bge-m3`)
- **`index.chunk_tokens`**, **`index.overlap_tokens`**: chunk size and overlap (400 and 80)
- **`ask.mode`**, **`ask.llm_model`**: how answers are written, and by which Gemini model
- **`server.*`**: the website's limits

API keys go in `.env` (gitignored), never in `config.yaml`.

## Hosting

The website and its API run on Render's free plan. See [hosting.md](hosting.md) for the API, limits, feedback page, data repo and deployment.

To run it locally, use `serve`. It needs `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` and `GEMINI_API_KEY` in `.env`, and `pip install -r requirements-server.txt`.

## Extending it

**A new embedding provider:** add a class to [`embeddings.py`](../src/podcast_skill/embeddings.py) that follows the `Embedder` protocol, then select it in `build_embedder()`. The website also checks in `embedder_for_index()` ([`server/app.py`](../src/podcast_skill/server/app.py)) that the index was built with a Cloudflare model, so update that too.

```python
class MyEmbedder:
    model: str = "my-model"
    dimensions = None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        # Return an L2-normalized float32 array of shape (len(texts), dim)
        ...
```

**A new transcript provider:** add a module to [`providers/`](../src/podcast_skill/providers), using `spotify.py` or `ivrit.py` as an example, and add its name to `build_providers()` in [`transcribe.py`](../src/podcast_skill/transcribe.py) and to `transcribe.providers`.
