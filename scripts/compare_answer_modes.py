"""Answer the same questions in agent mode and in pipeline mode, side by side.

    PYTHONPATH=src python scripts/compare_answer_modes.py --data-dir "data/Einat Natan" "question 1" "question 2"

Uses the Gemini key and Cloudflare token from the environment or .env (free tiers): each question
costs up to `ask.max_turns` Gemini calls in agent mode and 2 in pipeline mode, plus a few
embedding requests. Prints one JSON object per question and mode: the answer, references, model
calls, tools used and the time taken. `--modes agent` runs agent mode only.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

from podcast_skill.ask import Asker
from podcast_skill.config import load_config, load_dotenv
from podcast_skill.paths import ShowPaths
from podcast_skill.server.app import embedder_for_index, find_index_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--data-dir", required=True, help="Show folder: episodes.csv, index/")
    parser.add_argument("--modes", default="agent,pipeline")
    parser.add_argument("--pause", type=float, default=5.0, help="Seconds between questions (free-tier per-minute limit)")
    args = parser.parse_args()
    load_dotenv()
    base = load_config()
    paths = ShowPaths.at(Path(args.data_dir))
    db_file = find_index_file(paths.root, None, "bge-m3.db")
    askers = {}
    for mode in args.modes.split(","):
        config = copy.deepcopy(base)
        config.setdefault("ask", {})["mode"] = mode
        askers[mode] = Asker(config, paths, embedder=embedder_for_index(config, db_file), index_file=db_file)
        if mode == "agent":
            asker = askers[mode]
            print(f"agent: keyword search {'on' if asker.keyword else 'off'}, {len(asker.outlines)} outlines",
                  file=sys.stderr)
    for n, question in enumerate(args.questions):
        for mode, asker in askers.items():
            if n or mode != next(iter(askers)):
                time.sleep(args.pause)
            started = time.monotonic()
            result = asker.ask(question)
            data = result.to_dict()
            data.update(mode=mode, seconds=round(time.monotonic() - started, 1))
            print(json.dumps(data, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
