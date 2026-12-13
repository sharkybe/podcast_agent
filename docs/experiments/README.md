# Experiments

One file per experiment, named `YYYY-MM-DD-<topic>.md`, each with the same sections:
motivation, method, results, conclusions (plus cost and how to re-run).

| Date | Experiment | Conclusion |
|---|---|---|
| 2026-11-23 | [Chunk size for Hebrew retrieval](2026-11-23-chunk-size-hebrew.md) | Keep 400/80 tokens: bigger chunks are worse |
| 2026-12-13 | [Free embedding models vs text-embedding-3-large](2026-12-13-free-embedding-models.md) | Gemini free tier caps at 1,000 chunks/day (can't build the index); local multilingual-e5-large and bge-m3 look on par with OpenAI (fair baseline pending a new key) |
