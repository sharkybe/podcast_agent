# Free embedding models vs text-embedding-3-large (Hebrew)

**Date:** 2026-12-13 · **Corpus:** 252 episodes of "אמא אבא", 22,910 chunks (400/80 OpenAI tokens) · **Result:** both free local models beat text-embedding-3-large; Gemini's free tier can't build the index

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

## Results

Same 22,910 chunks and 50 questions for every row. OpenAI rows use the stored chunk vectors; the
local models ran on a MacBook (Apple GPU through MPS, 64 GB RAM) with sentence-transformers, at their
own size of 1024 dims. The live server uses the **512d** OpenAI index.

| model | passage@1 | passage@5 | passage@10 | MRR | episode@1 | episode@10 | topic ep@1 | budget@4000 | index MB |
|---|---|---|---|---|---|---|---|---|---|
| text-embedding-3-large @3072d | 0.34 | 0.56 | 0.66 | 0.43 | 0.42 | 0.76 | 0.38 | 0.66 | 282 |
| text-embedding-3-large @1536d | 0.26 | 0.56 | 0.66 | 0.40 | 0.38 | **0.80** | **0.46** | 0.66 | 141 |
| text-embedding-3-large @1024d | 0.28 | 0.52 | 0.60 | 0.38 | 0.38 | 0.74 | 0.38 | 0.60 | 94 |
| text-embedding-3-large @768d | 0.30 | 0.52 | 0.60 | 0.41 | 0.40 | 0.72 | 0.38 | 0.60 | 70 |
| text-embedding-3-large @512d (live) | 0.20 | 0.48 | 0.64 | 0.34 | 0.32 | 0.74 | 0.31 | 0.64 | 47 |
| **multilingual-e5-large @1024d** | **0.46** | **0.70** | **0.76** | **0.57** | 0.50 | **0.80** | 0.31 | **0.76** | 94 |
| **bge-m3 @1024d** | **0.46** | 0.64 | 0.70 | 0.54 | **0.52** | 0.78 | **0.46** | **0.76** | 94 |

| local model | embed corpus | query (median, one question) | peak RAM of the eval process |
|---|---|---|---|
| multilingual-e5-large | 6.4 min | 45–81 ms | 5.9 GB (3.4 GB resident) |
| bge-m3 | 6.4 min | 41–58 ms | 7.5 GB (4.7 GB resident) |

- One question is 0.02. e5-large vs OpenAI at full size: passage@1 +0.12, passage@5 +0.14, MRR
  +0.14, episode@1 +0.08, budget@4000 +0.10. Against the live 512d index the gap is larger
  (passage@1 0.46 vs 0.20). These gaps are well beyond noise. OpenAI only ties on episode@10 (1536d).
- e5-large is best at finding the exact passage; bge-m3 is the most balanced and best on topic
  questions ("which episode talks about X").
- OpenAI scores lower than in the chunk-size experiment (passage@1 0.34 vs 0.38) because the corpus
  grew from 149 to 252 episodes, so there are more distractors.
- Peak RAM includes all the matrices and the 3072d OpenAI index. A server that only embeds queries
  needs about 2.5 GB for the model plus the index.
- Chunks fit the models: median 120 XLM-R tokens, p90 147, none over e5's 512 limit.
- Index files written to the show's `index/` folder: `multilingual-e5-large.db` and `bge-m3.db`,
  111 MB each (vs 301 MB for the 3072d OpenAI index).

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

## Conclusions

- **Switch to a local model.** Both are free and retrieve Hebrew clearly better than
  text-embedding-3-large, and much better than the live 512d index. Re-indexing the whole corpus
  takes about 6.5 minutes on a Mac. Pick **bge-m3** if "which episode talks about X" matters most,
  **multilingual-e5-large** for exact passages.
- **The cost is RAM on the host:** about 2.5 GB for the query model plus the index. That needs a
  bigger host than Render's free plan (512 MB).
- **The Gemini free tier can't build this index** (1,000 chunks a day, about 23 days for the corpus).
  It stays an option for queries only, or for a paid one-time build (about $0.66).

## Cost

About $0.0004: one OpenAI call embedding the 50 questions (2,788 tokens). Local models ran on the
Mac and Gemini calls were on the free tier, both $0. (An earlier OpenAI attempt failed with an
expired key and was not charged.)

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
