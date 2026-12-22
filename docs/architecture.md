# Architecture

The full pipeline, from a podcast's feed to an answer on the chat page. For a short version, see the [README](../README.md).

[![Detailed architecture: getting transcripts, chunking and indexing, answering a question on the website, and the commands that use the same index](images/architecture.png)](images/architecture.png)

Click the image to open it at full size. Grey is a step in this repo's code, yellow is stored data, and blue is an outside service. The numbers below are the defaults in [`config.yaml`](../config.yaml).

## 1. Get the transcripts

Runs on your computer.

| Step | What happens | Code |
|---|---|---|
| Discover | Finds the show with iTunes search, reads its RSS feed, and matches episodes to Spotify. Writes `episodes.csv`, one row per episode. | [`discover.py`](../src/podcast_skill/discover.py) |
| Spotify transcript | Tried first. Reads the transcript from the episode page in a logged-in browser. | [`providers/spotify.py`](../src/podcast_skill/providers/spotify.py) |
| ivrit.ai Whisper | Used when Spotify gives no transcript. Downloads the MP3 and transcribes it locally in Hebrew. | [`providers/ivrit.py`](../src/podcast_skill/providers/ivrit.py) |
| Save | Writes `transcripts/<id>.txt` with `[m:ss]` times and no speaker names, and updates the episode's status. | [`transcribe.py`](../src/podcast_skill/transcribe.py) |

A re-run skips finished episodes and tries failed ones again.

## 2. Chunk and index

Runs on your computer.

| Step | What happens | Code |
|---|---|---|
| Chunk | Groups whole speaker turns into chunks of about 400 tokens, repeating up to 80 tokens from the previous chunk. | [`chunking.py`](../src/podcast_skill/chunking.py) |
| Embed | Cloudflare Workers AI runs bge-m3 and returns 1,024 numbers per chunk. | [`embeddings.py`](../src/podcast_skill/embeddings.py) |
| Store | Saves text, episode, start time and vector in one SQLite file, `bge-m3.db`. Only new or changed episodes are embedded again. | [`index.py`](../src/podcast_skill/index.py) |
| Publish | You push the index to the private data repo. Each Render build downloads it. | [`fetch_data.sh`](../scripts/fetch_data.sh) |

## 3. Answer a question

Runs on Render. The server loads the whole index into memory when it starts.

| Step | What happens | Code |
|---|---|---|
| Question | The chat page sends the question, up to 300 characters. | [`static/index.html`](../src/podcast_skill/server/static/index.html) |
| Check daily limits | 10 questions per person, 30 per IP address, and 300 written answers for the whole service. Counters are in Postgres. | [`server/app.py`](../src/podcast_skill/server/app.py), [`server/store.py`](../src/podcast_skill/server/store.py) |
| Rewrite | Gemini turns the question into one that stands on its own, plus 3 Hebrew search phrases. | [`ask.py`](../src/podcast_skill/ask.py), [`llm.py`](../src/podcast_skill/llm.py) |
| Embed | The question and the phrases are embedded in one request, with the same model as the index. | [`embeddings.py`](../src/podcast_skill/embeddings.py) |
| Search | Each vector is compared with every chunk. The top 20 for each are merged, keeping the best score. | [`index.py`](../src/podcast_skill/index.py), [`ask.py`](../src/podcast_skill/ask.py) |
| Pick passages | Takes the best 15, each with the chunk that follows it. | [`ask.py`](../src/podcast_skill/ask.py) |
| Answer | Gemini is told to answer only from those passages, in the host's style, marking its sources as `[n]`. | [`ask.py`](../src/podcast_skill/ask.py), [`einat_style.md`](../persona/einat_style.md) |
| Link sources | Matches each `[n]` to its episode, date, time and Spotify link. The transcript text itself is never sent to the page. | [`ask.py`](../src/podcast_skill/ask.py) |

If Gemini fails or the 300 daily answers are used up, the page lists the 5 most relevant episodes instead, and the question doesn't count against the listener's limit.

See [hosting.md](hosting.md) for the API, limits and deployment.

## The same index without the website

These run on your computer:

- **`search`** lists the 30 closest passages, grouped by episode. **`report`** saves the results as an HTML page.
- **Claude with [`SKILL.md`](../SKILL.md)** runs several searches, reads around the hits with `passage`, and writes the cited answer itself, without Gemini.
- **`ask`** runs the same rewrite, search and answer steps as part 3 in the terminal, without the daily limits.
