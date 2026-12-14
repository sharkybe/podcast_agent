"""Compare embedding models for retrieval on the chunks already in the show's index.

Every model searches the exact same chunks: the ones stored in the OpenAI index (400/80 tokens).
The OpenAI side reuses the stored chunk vectors, so only the eval questions are embedded with
OpenAI (and only with --with-openai, since that spends OpenAI credits). Each candidate (Gemini, or
an open model run locally with sentence-transformers) embeds every chunk and question, caching each
batch on disk so a run that hits a rate limit or is stopped can be resumed. Smaller sizes are made by keeping the first N values and renormalising (both models
are trained for that: OpenAI's `dimensions` and Gemini's `output_dimensionality` do the same).

Metrics and the "chunk contains the answer" rule are the ones in `chunk_eval.py`.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/embedding_eval.py \\
        --show-dir artifacts/<show> --questions eval/questions_he.jsonl \\
        --out artifacts/_embedding_experiment [--with-openai] \\
        [--models gemini-embedding-2,local:BAAI/bge-m3,local-onnx-int8:BAAI/bge-m3] [--footprint]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_eval import evaluate, summarize  # noqa: E402

from podcast_skill import episodes_csv as csvstore  # noqa: E402
from podcast_skill.chunking import tiktoken_counter  # noqa: E402
from podcast_skill.config import load_config, load_dotenv, section  # noqa: E402
from podcast_skill.embeddings import GeminiEmbedder, LocalEmbedder, normalize  # noqa: E402

OPENAI_MODEL = "text-embedding-3-large"


def truncate(vectors: np.ndarray, dims: int) -> np.ndarray:
    return normalize(vectors[:, :dims]) if dims < vectors.shape[1] else vectors


def load_index(db_file: Path) -> tuple[dict, list[dict], np.ndarray]:
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    rows, vectors = [], []
    for ep, t0, t1, text, blob in conn.execute(
            "SELECT episode_id, t_start, t_end, text, embedding FROM chunks ORDER BY id"):
        rows.append({"file": str(ep), "t_start": t0, "t_end": t1, "text": text})
        vectors.append(np.frombuffer(blob, dtype=np.float32))
    conn.close()
    return meta, rows, np.vstack(vectors)


def save_index(source: Path, vectors: np.ndarray, model: str, dims: int) -> Path:
    """Write an index file for `model` next to `source`, with the same chunks and the given vectors.

    Same schema and chunk ids as the OpenAI index, so `ask`/`serve` can load it as is. Full size is
    written as <model>.db, smaller sizes as <model>-<dims>d.db (the names `ShowPaths.index_file` uses).
    """
    full = dims >= vectors.shape[1]
    dst = source.with_name(f"{model}.db" if full else f"{model}-{dims}d.db")
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    out = sqlite3.connect(tmp)
    out.executescript("".join(r[0] + ";\n" for r in src.execute(
        "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'")))
    out.executemany("INSERT INTO meta VALUES (?, ?)", [("model", model), ("dimensions", "" if full else str(dims))])
    out.executemany("INSERT INTO indexed_episodes VALUES (?,?,?)", src.execute("SELECT * FROM indexed_episodes"))
    matrix = truncate(vectors, dims)
    chunks = src.execute("SELECT id, episode_id, chunk_index, t_start, t_end, text FROM chunks ORDER BY id")
    out.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
                    ((*row, matrix[i].astype(np.float32).tobytes()) for i, row in enumerate(chunks)))
    out.commit()
    out.execute("VACUUM")
    out.close()
    src.close()
    tmp.replace(dst)
    print(f"Wrote {dst} ({len(matrix):,} chunks, {matrix.shape[1]} dims, {dst.stat().st_size / 1e6:.0f} MB)")
    return dst


def pick_index(index_dir: Path) -> Path:
    """The full-size OpenAI index (the largest file), not the compact copy."""
    files = sorted(index_dir.glob(f"{OPENAI_MODEL}*.db"), key=lambda p: p.stat().st_size, reverse=True)
    if not files:
        raise SystemExit(f"No {OPENAI_MODEL} index in {index_dir}")
    return files[0]


def simplify(title: str) -> str:
    return re.sub(r"[^\w]+", " ", title).strip().lower()


def map_questions(questions: list[dict], episodes_file: Path) -> list[dict]:
    """Point each question at the live episode id, by episode title (file names changed in the relink)."""
    by_title = {}
    for e in csvstore.read_episodes(episodes_file):
        by_title.setdefault(e.title, e.id)
        by_title.setdefault(simplify(e.title), e.id)
    mapped, missing = [], []
    for q in questions:
        ep = by_title.get(q["episode_title"]) or by_title.get(simplify(q["episode_title"]))
        if ep is None:
            missing.append(q["episode_title"])
        mapped.append({**q, "transcript": str(ep)})
    if missing:
        raise SystemExit(f"Episode titles not found in {episodes_file}: {sorted(set(missing))}")
    return mapped


def embed_cached(embedder, texts: list[str], cache_dir: Path, batch: int, pause: float) -> np.ndarray:
    """Embed in batches, one .npy per batch, waiting and retrying on rate limits; resumes from the cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    n_batches = (len(texts) + batch - 1) // batch
    for b in range(n_batches):
        file = cache_dir / f"{b:05d}.npy"
        chunk = texts[b * batch:(b + 1) * batch]
        if file.exists():
            part = np.load(file)
            if len(part) == len(chunk):
                parts.append(part)
                continue
        for attempt in range(12):
            try:
                part = embedder.embed(chunk)
                break
            except Exception as error:   # google.genai.errors.ClientError 429 / ServerError 5xx
                text = str(error)
                if not any(code in text for code in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE")) \
                        or attempt == 11:
                    raise
                wait = min(300, 10 * 2 ** attempt)
                print(f"  batch {b + 1}/{n_batches}: {text[:120]} ... waiting {wait}s", flush=True)
                time.sleep(wait)
        np.save(file, part)
        parts.append(part)
        if (b + 1) % 10 == 0 or b + 1 == n_batches:
            print(f"  {b + 1}/{n_batches} batches", flush=True)
        if pause:
            time.sleep(pause)
    return np.vstack(parts)


def probe(spec: str, questions_file: str) -> None:
    """Child process for --footprint: load one local model on the CPU and embed questions one by one."""
    import resource

    kind, _, model = spec.partition(":")
    quantize = kind.removeprefix("local-") if kind != "local" else None
    texts = [json.loads(line)["question"] for line in Path(questions_file).read_text(encoding="utf-8").splitlines()
             if line.strip()][:20]
    started = time.time()
    embedder = LocalEmbedder(model, role="query", quantize=quantize, device="cpu")
    embedder.embed(texts[:1])
    load_seconds = time.time() - started
    latencies = []
    for text in texts[1:]:
        t0 = time.time()
        embedder.embed([text])
        latencies.append(time.time() - t0)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1e6 if sys.platform == "darwin" else peak / 1e3   # bytes on macOS, KB on Linux
    print(json.dumps({"spec": spec, "load_seconds": round(load_seconds, 1), "peak_rss_mb": round(peak_mb),
                      "query_ms_cpu": round(1000 * float(np.median(latencies)))}))


def footprint(specs: list[str], questions_file: str) -> list[dict]:
    import subprocess

    results = []
    for spec in specs:
        if not spec.startswith("local"):
            continue
        done = subprocess.run([sys.executable, __file__, "--probe", spec, "--questions", questions_file,
                               "--show-dir", ".", "--out", "."], capture_output=True, text=True)
        line = (done.stdout.strip().splitlines() or [""])[-1]
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            results.append({"spec": spec, "error": (done.stderr or done.stdout)[-500:]})
        print(json.dumps(results[-1]), flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show-dir", required=True, help="artifacts/<show> (episodes.csv and index/)")
    parser.add_argument("--index", help="OpenAI index file (default: the largest one in <show-dir>/index)")
    parser.add_argument("--questions", required=True, help="Eval set, JSON lines")
    parser.add_argument("--out", required=True, help="Folder for the embedding cache and results")
    parser.add_argument("--models", default="gemini-embedding-2",
                        help="Candidates, comma-separated: a Gemini model id, or local:<Hugging Face id> "
                             "(e.g. local:BAAI/bge-m3, local:intfloat/multilingual-e5-large)")
    parser.add_argument("--dims", default="3072,1536,1024,768,512", help="Vector sizes to score, comma-separated "
                        "(sizes above a model's own are skipped)")
    parser.add_argument("--footprint", action="store_true",
                        help="Also measure, per local model, a query-only process on the CPU: load time, "
                             "peak memory and latency of one question (what a server needs)")
    parser.add_argument("--probe", help=argparse.SUPPRESS)
    parser.add_argument("--local-batch", type=int, default=16, help="Texts per forward pass for local models")
    parser.add_argument("--batch", type=int, default=50, help="Texts per Gemini request (keep it fixed when resuming)")
    parser.add_argument("--pause", type=float, default=0.0, help="Seconds to wait between Gemini requests")
    parser.add_argument("--with-openai", action="store_true",
                        help="Embed the questions with OpenAI (spends credits; about 2k tokens)")
    parser.add_argument("--save-index", default="",
                        help="Also write an index file per candidate next to the OpenAI one at these sizes, e.g. 3072,768")
    args = parser.parse_args()
    if args.probe:
        probe(args.probe, args.questions)
        return 0

    load_dotenv()
    cfg = section(load_config(), "index")
    show = Path(args.show_dir)
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    db_file = Path(args.index) if args.index else pick_index(show / "index")
    meta, rows, openai_matrix = load_index(db_file)
    count = tiktoken_counter()
    for r in rows:
        r["tokens"] = count(r["text"])
    questions = map_questions(
        [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines() if line.strip()],
        show / "episodes.csv")
    gold_eps = {q["transcript"] for q in questions}
    missing = gold_eps - {r["file"] for r in rows}
    if missing:
        raise SystemExit(f"Episodes with questions are not in the index: {sorted(missing)}")
    print(f"{db_file.name}: {len(rows):,} chunks, {openai_matrix.shape[1]} dims, "
          f"{sum(r['tokens'] for r in rows):,} tokens; {len(questions)} questions")
    dims = [int(d) for d in args.dims.split(",")]
    qtexts = [q["question"] for q in questions]

    models: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}

    qcache = out / "cache" / f"questions-{OPENAI_MODEL}-{openai_matrix.shape[1]}.npy"
    if qcache.exists():
        models["openai"] = (openai_matrix, np.load(qcache), {})
    elif args.with_openai:
        from podcast_skill.embeddings import OpenAIEmbedder   # only for this one opt-in call

        stored_dims = int(meta.get("dimensions") or 0) or None
        embedder = OpenAIEmbedder(model=OPENAI_MODEL, dimensions=stored_dims,
                                  api_key_env=cfg.get("api_key_env") or "OPENAI_API_KEY")
        print(f"Embedding {len(qtexts)} questions with {OPENAI_MODEL} ({sum(count(t) for t in qtexts):,} tokens)")
        qvecs = embedder.embed(qtexts)
        np.save(qcache, qvecs)
        models["openai"] = (openai_matrix, qvecs, {})
    else:
        print("Skipping OpenAI: no cached question vectors and no --with-openai")

    for spec in [m.strip() for m in args.models.split(",") if m.strip()]:
        kind, _, model = spec.partition(":") if ":" in spec else ("gemini", "", spec)
        local = kind.startswith("local")
        quantize = kind.removeprefix("local-") if kind != "local" and local else None
        if local:
            doc = LocalEmbedder(model, role="document", batch_size=args.local_batch, quantize=quantize)
            query = LocalEmbedder(model, role="query", batch_size=args.local_batch, quantize=quantize)
            batch, pause = 500, 0.0     # cache granularity only; the model batches internally
        else:
            doc = GeminiEmbedder(model=model, role="document", batch_size=args.batch)
            query = GeminiEmbedder(model=model, role="query", batch_size=args.batch)
            batch, pause = args.batch, args.pause
        base = model.split("/")[-1]
        name = f"{base}-{quantize}" if quantize else base
        print(f"Embedding {len(rows):,} chunks with {model} (resumes from {out / 'cache'})")
        started = time.time()
        matrix = embed_cached(doc, [r["text"] for r in rows], out / "cache" / f"{name}-chunks", batch, pause)
        qvecs = embed_cached(query, qtexts, out / "cache" / f"{name}-questions", batch, 0)
        seconds = round(time.time() - started, 1)
        latencies = []
        for text in qtexts[:10]:   # one question per call, as the server embeds it
            t0 = time.time()
            try:
                query.embed([text])
                latencies.append(time.time() - t0)
            except Exception as error:
                print(f"  latency probe failed: {str(error)[:120]}")
                break
        models[name] = (matrix, qvecs, {"embed_seconds": seconds,
                                        "query_latency_ms": round(1000 * float(np.median(latencies))) if latencies else None})
        # Open models other than Matryoshka-trained ones lose a lot when cut short: score and save
        # them at their own size only.
        if quantize and (out / "cache" / f"{base}-chunks").exists() and base in models:
            # the realistic server setup: index built once with the full model, queries with int8
            models[f"{base} index + {quantize} queries"] = (models[base][0], qvecs, {"mrl": False})
        mrl = not local or model.startswith("google/embeddinggemma")
        models[name][2]["mrl"] = mrl
        sizes = [int(x) for x in args.save_index.split(",") if x.strip()]
        for d in (sizes if mrl else [matrix.shape[1]] if sizes else []):
            if d <= matrix.shape[1]:
                save_index(db_file, matrix, name, d)

    summary, per_question = [], []
    for name, (matrix, qvecs, extra) in models.items():
        mrl = extra.pop("mrl", True)
        for d in (dims if mrl else [matrix.shape[1]]):
            if d > matrix.shape[1]:
                continue
            label = f"{OPENAI_MODEL if name == 'openai' else name} @{d}d"
            results = evaluate(rows, truncate(matrix, d), questions, truncate(qvecs, d))
            entry = {"model": label, "dims": d, "index_mb": round(len(rows) * d * 4 / 1e6, 1),
                     **summarize(results), **extra}
            for kind in sorted({r["kind"] for r in results if r["kind"]}):
                sub = summarize([r for r in results if r["kind"] == kind])
                entry[f"{kind}_episode@1"] = sub["episode@1"]
                entry[f"{kind}_passage@5"] = sub["passage@5"]
            summary.append(entry)
            per_question += [{"model": label, **{k: v for k, v in r.items() if k != "budget_hit"},
                              **{f"budget{b}": v for b, v in r["budget_hit"].items()}} for r in results]
            print(json.dumps(entry, ensure_ascii=False))

    if args.footprint:
        run_meta_footprint = footprint([m.strip() for m in args.models.split(",") if m.strip()], args.questions)
    else:
        run_meta_footprint = []
    run_meta = {"footprint": run_meta_footprint, "index": db_file.name, "chunks": len(rows), "questions": len(questions),
                "chunk_tokens": sum(r["tokens"] for r in rows)}
    (out / "results.json").write_text(json.dumps({"meta": run_meta, "configs": summary}, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    with (out / "per_question.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_question[0]))
        writer.writeheader()
        writer.writerows(per_question)
    print(f"Wrote {out / 'results.json'} and {out / 'per_question.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
