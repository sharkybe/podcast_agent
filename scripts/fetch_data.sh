#!/usr/bin/env bash
# Render build step: data is already in this repo under data/, nothing to fetch.
set -euo pipefail

dest="${PODCAST_DATA_DIR:-data}"

test -d "$dest" || { echo "ERROR: $dest folder not found (data must be in this repo)" >&2; exit 1; }
test -f "$dest/אמא-אבא-עינת-נתן-ויובל-נתן/episodes.csv" || { echo "ERROR: episodes.csv missing in $dest" >&2; exit 1; }
ls "$dest"/אמא-אבא-עינת-נתן-ויובל-נתן/index/*.db >/dev/null 2>&1 || { echo "ERROR: no index/*.db in $dest" >&2; exit 1; }
echo "Data ready in $dest: $(ls "$dest"/אמא-אבא-עינת-נתן-ויובל-נתן/index/*.db | xargs -n1 basename | tr '\n' ' ')"