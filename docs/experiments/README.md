# Experiments

One file per experiment, named `YYYY-MM-DD-<topic>.md`, each with the same sections:
motivation, method, results, conclusions (plus cost and how to re-run).

| Date | Experiment | Conclusion |
|---|---|---|
| 2026-11-23 | [Chunk size for Hebrew retrieval](2026-11-23-chunk-size-hebrew.md) | Keep 400/80 tokens: bigger chunks are worse |
| 2026-12-13 | [Free embedding models vs text-embedding-3-large](2026-12-13-free-embedding-models.md) | Local multilingual-e5-large and bge-m3 beat OpenAI (passage@1 0.46 vs 0.34); Gemini free tier can't build the index; int8 bge-m3 queries keep full quality, 2.7× faster |
