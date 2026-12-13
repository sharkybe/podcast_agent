# Free embedding models vs text-embedding-3-large (Hebrew)

**Date:** 2026-12-13 · **Corpus:** 252 episodes of "אמא אבא", 22,910 chunks (400/80 OpenAI tokens) · **Status:** local models scored; Gemini blocked by the free-tier daily quota; OpenAI baseline waiting for a new API key

## Motivation

The index and every query use OpenAI `text-embedding-3-large`, which costs money (about $1 to embed
the corpus, plus every query). We want to know whether a free model retrieves Hebrew passages as
well, starting with Gemini (`gemini-embedding-2`, free tier with an AI Studio key) and then local
open models.

## Method

- **Eval set:** `eval/questions_he.jsonl`, the same 50 Hebrew questions as the
  [chunk-size experiment](2026-11-23-chunk-size-hebrew.md) (37 `detail`, 13 `topic`), mapped to the
  live episode ids by title.
- **Same chunks for every model:** the 22,910 chunks stored in the current OpenAI index
  (`text-embedding-3-large.db`). The OpenAI side reuses the stored chunk vectors, so only the 50
  questions need OpenAI (about 2k tokens). Every other model embeds every chunk (as a document) and
  question (as a query), with the prefixes it was trained with (`query: `/`passage: ` for e5, the
  `task: search result | query:` / `title: none | text:` format for Gemini, none for bge-m3).
- **Sizes:** Matryoshka-trained models (OpenAI, Gemini) at 3072, 1536, 1024, 768 and 512 dims, made
  by truncating and renormalising. Other models only at their own size.
- **Metrics:** passage@k, episode@k, MRR and budget@N, as in the chunk-size experiment.
- **Script:** `scripts/embedding_eval.py` (`--models`, `--with-openai`, `--save-index`).

## Results: local open models

Run on a MacBook (Apple GPU through MPS, 64 GB RAM) with sentence-transformers. Each model embedded
the full 22,910 chunks at its own size of 1024 dims.

| model | passage@1 | passage@5 | passage@10 | MRR | episode@1 | episode@10 | topic ep@1 | budget@4000 | embed time | query ms | peak RAM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| multilingual-e5-large | **0.46** | **0.70** | **0.76** | **0.57** | 0.50 | **0.80** | 0.31 | **0.76** | 6.4 min | 45–81 | 5.9 GB |
| bge-m3 | **0.46** | 0.64 | 0.70 | 0.54 | **0.52** | 0.78 | **0.46** | **0.76** | 6.4 min | 41–58 | 7.5 GB |
| *ref: text-embedding-3-large, 2026-11-23 (149 episodes, not the same corpus)* | *0.38* | – | *0.74* | *0.48* | *0.48* | *0.90* | *0.46* | *0.74* | – | – | – |

- "query ms" is the median time to embed one question (10 probes), across two runs.
- "peak RAM" is the `/usr/bin/time -l` peak footprint of the whole eval process, which also holds
  the 22,910×1024 matrices and the 3072d OpenAI index. Resident size was 3.4 GB (e5) and 4.7 GB
  (bge-m3). A server that only embeds queries needs about 2.5 GB for the model plus the index.
- Chunks fit the models: median 120 XLM-R tokens, p90 147, none over e5's 512 limit.
- Index files written to the show's `index/` folder: `multilingual-e5-large.db` and `bge-m3.db`,
  111 MB each (vs 301 MB for the 3072d OpenAI index).
- The reference row is the 400/80 result of the chunk-size experiment, on an older snapshot with
  fewer episodes (149, so fewer distractors). It is only a rough guide until the OpenAI questions are
  embedded against the same 22,910 chunks.

**Reading:** the two local models are close. e5 is a little better at finding the passage
(passage@5 0.70 vs 0.64); bge-m3 is better at "which episode is about X" (topic ep@1 0.46 vs 0.31).
With 50 questions one question is 0.02, so most gaps are within noise. Both score at or above the
old OpenAI numbers on passage metrics, on a larger corpus, and lower on episode@10.

## What happened with Gemini

- **Free-tier limits** (from the 429 errors): 100 embed requests per minute and **1,000 per day**
  per project and model (`EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier`). **Each text
  in a batch counts as one request**, so a 50-chunk call uses 50.
- The daily cap was hit after 950 chunks (about 4% of the corpus). Embedding all 22,910 chunks once
  would take **about 23 days**, and each new episode (~90 chunks) a tenth of a day's quota. The free
  tier is fine for queries, not for building the index.
- Gemini's tokenizer is much cheaper for Hebrew: about 144 tokens per chunk vs ~333 tiktoken tokens.
  So a paid one-time build would be ~3.3M tokens, about $0.66 at $0.20/M (half with the Batch API).
- The 950 Gemini vectors are cached in `artifacts/_embedding_experiment/cache/` (not in git).

## OpenAI baseline

The one approved OpenAI call (embedding the 50 questions, ~$0.0003) failed with 401
`expired_secret_key`; nothing was charged. It needs a valid key in `.env`, then a run with
`--with-openai` (all other vectors come from the cache).

## Conclusions

- **The Gemini free tier can't build this index** (1,000 chunks a day ≈ 23 days for the corpus).
- **Local models are practical:** about 6.5 minutes each for the whole corpus on a Mac, $0, with
  quality that looks comparable to OpenAI on this eval set. Not confirmed until the OpenAI baseline
  runs on the same chunks.
- Serving a local model needs about 2.5 GB of RAM for the weights, plus the index: a bigger host than
  Render's free plan (512 MB).

## Cost

$0. Local models ran on the Mac, Gemini calls were on the free tier, and the one OpenAI call failed
(expired key) and was not charged.

## Re-run

```
# Gemini (free tier: ~1,000 chunks a day; resumes from the cache)
PYTHONPATH=src .venv/bin/python scripts/embedding_eval.py \
  --show-dir <data>/<show> --questions eval/questions_he.jsonl \
  --out artifacts/_embedding_experiment --save-index 3072,768 --pause 30 [--with-openai]

# local models (pip install -r requirements-local.txt)
PYTHONPATH=src .venv/bin/python scripts/embedding_eval.py \
  --show-dir <data>/<show> --questions eval/questions_he.jsonl \
  --out artifacts/_embedding_experiment \
  --models local:intfloat/multilingual-e5-large,local:BAAI/bge-m3 --save-index 1024
```

Raw outputs (`results.json`, `per_question.csv`, and the vector cache) are in
`artifacts/_embedding_experiment/`, which is not in git.
