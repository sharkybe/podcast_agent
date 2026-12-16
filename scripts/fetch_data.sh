#!/usr/bin/env bash
# Render build step: clone the data repo (podcast_agent_data, large files in Git LFS) and put its
# data/<show>/ folder at data/<show>/ in this repo.
#
# Env (set in the Render dashboard):
#   GITHUB_TOKEN   fine-grained GitHub token with read-only "Contents" access to podcast_agent_data
#   DATA_REPO      optional, owner/name of the data repo (default: sharkybe/podcast_agent_data)
#   DATA_REPO_REF  optional branch or tag (default: the repo's default branch)
#
# The clone always goes to data/ in the repo root. The server (PODCAST_DATA_DIR) is pointed at data/
# or at the show folder inside it; a folder holding exactly one show works either way.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$repo_root/data"
DATA_REPO="${DATA_REPO:-sharkybe/podcast_agent_data}"

if [ -n "${DATA_REPO_URL:-}" ]; then
  url="$DATA_REPO_URL"   # any git URL (tests, mirrors)
elif [ -n "${GITHUB_TOKEN:-}" ]; then
  url="https://x-access-token:${GITHUB_TOKEN}@github.com/${DATA_REPO}.git"
elif [ -n "${RENDER:-}" ]; then
  echo "ERROR: GITHUB_TOKEN is not set. Add it in Render > Environment (read-only token for ${DATA_REPO})." >&2
  exit 1
else
  # Local run: SSH keys of the person running it
  url="git@github.com:${DATA_REPO}.git"
fi

# Render's Python image has no git-lfs; install it without root.
if ! command -v git-lfs >/dev/null 2>&1; then
  echo "Installing git-lfs..."
  tmp="$(mktemp -d)"
  curl -fsSL https://github.com/git-lfs/git-lfs/releases/download/v3.8.1/git-lfs-linux-amd64-v3.8.1.tar.gz \
    -o "$tmp/git-lfs.tar.gz"
  tar xzf "$tmp/git-lfs.tar.gz" -C "$tmp"
  mkdir -p "$HOME/.local/bin"
  cp "$tmp"/git-lfs-*/git-lfs "$HOME/.local/bin/"
  rm -rf "$tmp"
  export PATH="$HOME/.local/bin:$PATH"
fi
git lfs install --skip-repo >/dev/null

# A fresh clone every build: a left-over data/ (build cache) would make `git clone` fail.
clone="$repo_root/.data_clone"
rm -rf "$dest" "$clone"
branch_args=()
if [ -n "${DATA_REPO_REF:-}" ]; then
  branch_args=(--branch "$DATA_REPO_REF")
fi
echo "Cloning ${DATA_REPO}"
GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --depth 1 "${branch_args[@]}" "$url" "$clone"

# Download only the LFS files the server needs, to stay inside GitHub's free LFS bandwidth:
# INDEX_FILE (the index of config.yaml's index.embedding_model) when the repo has it; else a compact
# index (<model>-<N>d.db) without the full-size ones; else everything.
INDEX_FILE="${INDEX_FILE:-bge-m3.db}"
lfs_files="$(git -C "$clone" lfs ls-files -n)"
indexes="$(printf '%s\n' "$lfs_files" | grep '/index/.*\.db$' || true)"
if printf '%s\n' "$indexes" | grep -q -- "/index/${INDEX_FILE}\$"; then
  skip="$(printf '%s\n' "$indexes" | grep -v -- "/index/${INDEX_FILE}\$" || true)"
elif printf '%s\n' "$indexes" | grep -q -- '-[0-9]*d\.db$'; then
  skip="$(printf '%s\n' "$indexes" | grep -v -- '-[0-9]*d\.db$' || true)"
else
  skip=""
fi
if [ -n "$skip" ]; then
  echo "Skipping unused index: $(printf '%s\n' "$skip" | while IFS= read -r f; do basename "$f"; done | tr '\n' ' ')"
  git -C "$clone" lfs pull --exclude="$(printf '%s\n' "$skip" | paste -sd, -)"
  while IFS= read -r f; do rm -f "$clone/$f"; done <<< "$skip"   # pointers would look like tiny indexes
else
  git -C "$clone" lfs pull
fi
rm -rf "$clone/.git"   # drops the token from the clone's config, and the duplicate LFS objects

# The data repo keeps the show under data/<show>/; older layouts had <show>/ at the root.
if [ -d "$clone/data" ]; then
  mv "$clone/data" "$dest"
  rm -rf "$clone"
else
  mv "$clone" "$dest"
fi

# Exactly one show folder (one with episodes.csv), whatever its name
shows=()
for d in "$dest"/*/; do [ -f "$d/episodes.csv" ] && shows+=("${d%/}"); done
[ "${#shows[@]}" -eq 1 ] || { echo "ERROR: expected one show folder with episodes.csv in ${DATA_REPO}, found ${#shows[@]}" >&2; exit 1; }
show_dir="${shows[0]}"
ls "$show_dir"/index/*.db >/dev/null 2>&1 || { echo "ERROR: no index/*.db in $show_dir" >&2; exit 1; }
# An LFS pointer instead of the real file means the LFS download failed (e.g. LFS bandwidth quota)
for db in "$show_dir"/index/*.db; do
  if head -c 100 "$db" | grep -q "git-lfs.github.com/spec"; then
    echo "ERROR: $(basename "$db") is still a Git LFS pointer; the LFS download failed" >&2
    exit 1
  fi
done
# Keyword index next to each vector index (agent mode), so the server doesn't build it at startup
for db in "$show_dir"/index/*.db; do
  PYTHONPATH="$repo_root/src" "$(command -v python || command -v python3)" -m podcast_skill.keyword "$db" || echo "WARNING: no keyword index for $(basename "$db"); the server will try at startup" >&2
done
echo "Data ready in data/$(basename "$show_dir"): $(cd "$show_dir/index" && ls -l *.db | awk '{print $NF" ("$5" bytes)"}' | tr '\n' ' ')"
