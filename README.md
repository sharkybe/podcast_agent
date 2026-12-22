# podcast_agent

Turn a podcast into something you can ask questions about.

![How the podcast chat works: episodes become transcripts, chunks and a vector index; a question from the chat page goes through Retrieve, Augment and Generate and comes back as an answer with links to the episodes](docs/images/how-it-works.png)

## What it does

Listeners ask a question in a chat page and get a written answer based on what was said in the episodes, with links to the episodes it came from. It uses **RAG** (retrieval-augmented generation): before the AI answers, the backend looks up the most relevant passages and gives them to it to work from.

**Prepare the index** (top row, once for each new episode)

1. **Podcast episodes**: find the show and list its episodes from its public feed.
2. **Transcripts**: take each episode's text from Spotify, or transcribe the audio with an [ivrit.ai](https://www.ivrit.ai) Whisper model when Spotify has none.
3. **Chunks**: split each transcript into passages of about 400 tokens.
4. **Vector index**: save each chunk as numbers that capture its meaning (an embedding).

**Answer a question** (bottom row, every time someone asks)

1. **Frontend**: the listener types a question in the chat page.
2. **Retrieve**: the backend finds the passages closest in meaning to the question.
3. **Augment**: it puts the best 15 passages together with the question.
4. **Generate**: Gemini writes an answer from those passages, and the chat page shows it with links to the episodes.

For every step, service and data store, see [Architecture](docs/architecture.md).

## Overview

A four-step pipeline that builds a searchable knowledge base from podcast transcripts:

| Step | Command | What it does |
|---|---|---|
| 1. **discover** | `podcast_skill discover "<name or link>"` | Finds the show, lists episodes from RSS, links to Spotify |
| 2. **transcribe** | `podcast_skill transcribe` | Downloads transcripts (Spotify + local Whisper fallback) |
| 3. **index** | `podcast_skill index` | Splits transcripts into chunks, embeds them, stores in SQLite |
| 4. **search** | `podcast_skill search "<question>"` | Semantic search over indexed transcripts, grouped by episode |

Outputs live under `artifacts/<show-slug>/`. All settings in one `config.yaml` (one section per step).

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/playwright install chromium     # only needed if Chrome is not installed
export PYTHONPATH=src

# Step 1: find the show and list episodes
.venv/bin/python -m podcast_skill discover "show name"   # then re-run with --pick N

# Step 2: download transcripts (Spotify + optional local Whisper)
.venv/bin/python -m podcast_skill transcribe --limit 2

# Step 3: embed transcripts (needs a free Cloudflare account; see "Embedding" below)
# put CLOUDFLARE_ACCOUNT_ID=... and CLOUDFLARE_API_TOKEN=... in .env (gitignored)
.venv/bin/python -m podcast_skill index

# Step 4: search (or use the agent — see below)
.venv/bin/python -m podcast_skill search "in which episodes do they talk about food?"
.venv/bin/python -m podcast_skill status                  # check coverage

# Tests (offline, 72 tests)
.venv/bin/python -m pytest
```

## How search works

Search is **semantic (vector) similarity**, not keyword matching. Here's the full pipeline:

### 1. Chunking
Each transcript is split into ~400-token chunks (configurable via `index.chunk_tokens`):
- Chunks are built from **whole speaker turns**, so they never start or end mid-sentence.
- Each chunk tracks its position in the episode (`t_start`, `t_end` in seconds).
- Timestamps are **stripped from the chunk text** (they add noise to embeddings) but kept as metadata for citation.
- An 80-token overlap (configurable via `index.overlap_tokens`) repeats the tail of each chunk at the start of the next, preventing boundary cuts.

### 2. Embedding
Each chunk text is passed through **BAAI's bge-m3** (multilingual, 1024 dimensions), run by [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/models/bge-m3/) and called over its REST API (`@cf/baai/bge-m3`). The result is an L2-normalized float32 vector — so a **dot product equals cosine similarity**. Questions are embedded the same way at search time.

Workers AI's free plan includes 10,000 neurons a day (about 9M bge-m3 tokens); past that, calls fail until the daily reset unless the account is on the paid plan ($0.012 per 1M tokens). Setup: create a free Cloudflare account, copy the account ID, and create an API token with the **Workers AI** permission. Put both in `.env` as `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`.

Embedders follow a simple `Embedder` protocol (`embed(texts) -> np.ndarray`). Adding another provider means implementing that one class in `src/podcast_skill/embeddings.py`.

### 3. Storage
Embeddings are stored in **SQLite** — one file per show and model (`artifacts/<show>/index/<model>.db`):

```sql
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    t_start INTEGER NOT NULL,   -- seconds: start of the chunk in the episode
    t_end INTEGER NOT NULL,     -- seconds: end of the chunk
    text TEXT NOT NULL,         -- chunk text (timestamps stripped)
    embedding BLOB NOT NULL     -- raw float32 bytes
);
```

This is **not a vector database** — it's SQLite with raw binary blobs. The entire index (all vectors) is loaded into a single NumPy matrix at search time, and similarity is computed with exact brute-force dot product. For tens of thousands of chunks this takes milliseconds, so no FAISS or Pinecone is needed.

### 4. Search query
1. The user's question is embedded with the same model.
2. Dot product is computed between the query vector and every chunk vector in the matrix.
3. The top-k chunks (default 30, configurable via `index.top_chunks` or `-k`) are retrieved.
4. Results are **grouped by episode**: episodes ranked by their best chunk score, each with its matching passages in timestamp order.

Scores are cosine similarity (typically 0.4–0.5 for relevant passages). They are **not calibrated percentages** — a high score can still be off-topic, and vector search always returns something even when the topic was never discussed. Relevance must be judged by reading the text.

### Indexing is incremental
- Each episode has a content hash (transcript + chunk settings). Only changed episodes are re-embedded.
- Episodes that are no longer `done` (transcript removed) are automatically purged from the index.
- One transaction per episode: an interrupted run resumes at the next episode.

## Answering questions: two options

Once transcripts are indexed, you can answer questions about the podcast in two ways:

### Option A — Using Claude (the agent)

**No extra code needed.** Claude Code itself is the answering engine, following instructions in [`SKILL.md`](SKILL.md).

**How it works:**
1. Claude runs `status` to check coverage (how many episodes have transcripts).
2. Claude runs multiple `search "<phrase>" --json -k 40` calls with different phrasings and synonyms (in the transcript's language, e.g. Hebrew).
3. Claude reads the returned passages and judges relevance — dropping off-topic hits even if scores are high.
4. Claude uses `passage EPISODE --from T` to widen context around promising hits (a question and answer often span neighbouring chunks).
5. Claude synthesises a final answer, citing every claim as `#id title (date) [m:ss]`.

**Pros:**
- No additional API costs: the bge-m3 embeddings run on Cloudflare's free tier.
- Claude can reason about relevance, handle ambiguity, and adapt search queries dynamically.
- No prompt engineering or API integration required — just follow `SKILL.md`.

**Cons:**
- Requires Claude Code access (Pro/Max/Team subscription or Anthropic API key).
- Not automatable as a standalone command — requires an interactive agent.

**Usage:** Ask Claude a question about the podcast ("in which episodes do they talk about parenthood?") and it will follow the steps in `SKILL.md` automatically.

### Option B — `ask`, with the Gemini free tier

`ask` answers without Claude, with Gemini's free tier and the same index. It is what the hosted chat
page runs. It has two modes (`ask.mode` in `config.yaml`):

- **agent** (default, `src/podcast_skill/agent.py`): search first, then let Gemini look further.
  1. The question is embedded once and searched two ways, by meaning (vectors) and by words (a
     SQLite FTS5 keyword index, `<index>.db.fts`), and the rankings are fused. No model call yet.
  2. Gemini gets the best 8 passages and five tools. Most questions are answered right away, in one
     call. When the passages are not enough it can call:
     - `search_transcripts`: up to 3 Hebrew phrasings in one call, optionally inside one episode;
     - `read_around`: the chunks before and after a passage, as one stretch;
     - `read_section`: a stretch of an episode by time;
     - `episode_outline`: an episode's summary and sections (only once `outlines.json` exists);
     - `find_episodes`: episodes by title words, number, dates, or the latest ones.
     Only `search_transcripts` calls an API (one embedding request); the rest read local data.
  3. At most 3 Gemini calls per question (`ask.max_turns`); on the last one tools are off, so it
     has to answer. Passages keep their id (`[P3]`) across turns, and the answer's markers become
     references (episode, date, time).
- **pipeline**: Gemini writes 3 search queries, they are searched, and Gemini answers: always 2 calls.

If Gemini is busy or over its limit, the answer is a list of the most relevant episodes instead.

```bash
# GEMINI_API_KEY in .env (free key from https://aistudio.google.com/apikey)
.venv/bin/python -m podcast_skill ask "your question"                  # --mode pipeline to compare
.venv/bin/python -m podcast_skill outline --limit 100                  # episode outlines for agent mode (one call each)
PYTHONPATH=src .venv/bin/python scripts/compare_answer_modes.py --data-dir "<show folder>" "question" ...
```

`outline` writes `artifacts/<show>/outlines.json`, one Gemini call per episode, saving after each one
and continuing where it stopped. The free tier allows about 500 calls a day, so run it in batches
(`--limit`, default 100), ideally with a key from a separate Google Cloud project so it doesn't use up
the live site's daily calls. Copy the file into the data repo's show folder to use it on the server.

### Comparison

| | Option A (Claude) | Option B (Gemini API) |
|---|---|---|
| **Setup** | None — just follow SKILL.md | Gemini API key (free) |
| **Cost** | Embedding only (free tier) | Embedding + LLM API calls (free tiers) |
| **Automation** | Interactive agent only | Standalone CLI command |
| **Flexibility** | Claude adapts queries dynamically | Search first, then up to 2 rounds of tools |
| **Best for** | Ad-hoc exploration, complex questions | Scripts, integrations, batch Q&A |

## Commands reference

| Command | Description |
|---|---|
| `discover "<name or link>"` | Find show, list episodes from RSS feed. Re-run with `--pick N`. |
| `transcribe [--show SLUG]` | Download transcripts (Spotify + local Whisper fallback). |
| `index [--show SLUG]` | Embed transcripts into SQLite index (incremental). |
| `search "<query>" [--json]` | Semantic search, grouped by episode. `--json` for full text. |
| `passage EPISODE --from T [--to T]` | Read a transcript stretch around a timestamp. |
| `status [--show SLUG]` | Show coverage: how many episodes are done/unavailable/failed. |
| `report [questions...]` | Run questions as searches, write an HTML report page. |
| `ask "<question>" [--mode agent\|pipeline]` | Answer with Gemini (free tier), with references. |
| `outline [--limit N]` | Write episode outlines for agent mode (one Gemini call per episode). |

## Configuration (`config.yaml`)

One file, one section per step:

- **`paths.artifacts_dir`**: Output directory (default: `artifacts/`).
- **`discover.search_country`**: iTunes storefront country code.
- **`transcribe.providers`**: Provider order (default: `[spotify, ivrit]`).
- **`index.embedding_model`**: Workers AI embedding model (default: `@cf/baai/bge-m3`; the index file is named after its last part, `bge-m3.db`).
- **`index.chunk_tokens`**: Target chunk size (default: 400).
- **`index.overlap_tokens`**: Overlap between chunks (default: 80).
- **`index.top_chunks`**: Passages per search (default: 30).

API keys go in `.env` (gitignored), never in `config.yaml`. The CLI loads `.env` automatically via `load_dotenv()`.

## Adding a new embedding provider

Add a class to `src/podcast_skill/embeddings.py` that implements the `Embedder` protocol:

```python
class MyEmbedder:
    model: str = "my-model"
    dimensions = None
    
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        # Return L2-normalized float32 array of shape (len(texts), dim)
        ...
```

Then update `build_embedder()` to select it by config. The index and search code use the embedder through its interface — no changes needed elsewhere.

## Adding a new transcript provider

Add a module to `src/podcast_skill/providers/` that implements the provider protocol. The CLI tries providers in order from `transcribe.providers`. See `providers/spotify.py` and `providers/ivrit.py` for examples.

## Hosting (ask API + web page)

Run the same answers as a live web page and REST API on Render's free plan. See [docs/hosting.md](docs/hosting.md).

```
.venv/bin/python -m podcast_skill serve            # open http://127.0.0.1:8000
```

Requires `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` and `GEMINI_API_KEY` in `.env`. Data (transcripts + index) lives under
`data/<show>/` — push updates to this repo and redeploy on Render.

## Agent instructions

Full agent-facing instructions: [`SKILL.md`](SKILL.md).
<EOF>