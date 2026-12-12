#!/usr/bin/env bash
# Render build step: clone the data repo (podcast_agent_data, large files in Git LFS) into data/.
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
show="אמא-אבא-עינת-נתן-ויובל-נתן"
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
rm -rf "$dest"
branch_args=()
if [ -n "${DATA_REPO_REF:-}" ]; then
  branch_args=(--branch "$DATA_REPO_REF")
fi
echo "Cloning ${DATA_REPO} into data/"
git clone --quiet --depth 1 "${branch_args[@]}" "$url" "$dest"
git -C "$dest" lfs pull
rm -rf "$dest/.git"   # drops the token from the clone's config, and the duplicate LFS objects

test -f "$dest/$show/episodes.csv" || { echo "ERROR: $show/episodes.csv missing in ${DATA_REPO}" >&2; exit 1; }
ls "$dest/$show"/index/*.db >/dev/null 2>&1 || { echo "ERROR: no $show/index/*.db in ${DATA_REPO}" >&2; exit 1; }
# An LFS pointer instead of the real file means the LFS download failed (e.g. LFS bandwidth quota)
for db in "$dest/$show"/index/*.db; do
  if head -c 100 "$db" | grep -q "git-lfs.github.com/spec"; then
    echo "ERROR: $(basename "$db") is still a Git LFS pointer; the LFS download failed" >&2
    exit 1
  fi
done
echo "Data ready: $(cd "$dest/$show/index" && ls -l *.db | awk '{print $NF" ("$5" bytes)"}' | tr '\n' ' ')"
