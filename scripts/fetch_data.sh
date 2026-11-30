#!/usr/bin/env bash
# Render build step: clone the data repo (with Git LFS for large DB files).
set -euo pipefail

# Use HTTPS with a GitHub token (Render doesn't have SSH keys)
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
if [ -n "$GITHUB_TOKEN" ]; then
  DATA_REPO="https://x-access-token:${GITHUB_TOKEN}@github.com/sharkybe/podcast_agent_data.git"
else
  DATA_REPO="git@github.com:sharkybe/podcast_agent_data.git"
fi
dest="${PODCAST_DATA_DIR:-data}"

# Install git-lfs if not present (Render's Python image doesn't include it).
# We install to ~/.local/bin since /usr/local/bin requires root.
if ! command -v git-lfs &>/dev/null; then
  echo "Installing git-lfs for Render build..."
  curl -sL https://github.com/git-lfs/git-lfs/releases/download/v3.8.1/git-lfs-linux-amd64-v3.8.1.tar.gz -o /tmp/git-lfs.tar.gz
  tar xzf /tmp/git-lfs.tar.gz -C /tmp
  mkdir -p ~/.local/bin
  cp /tmp/git-lfs-*/git-lfs ~/.local/bin/
  export PATH="$HOME/.local/bin:$PATH"
  rm -rf /tmp/git-lfs-*
  git lfs install
fi

# StrictHostKeyChecking=accept-new auto-accepts GitHub's SSH key on first connect
# (Render rebuilds from scratch each deploy, so this is safe)
export GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=accept-new"
echo "Cloning data from: $DATA_REPO"
git clone "$DATA_REPO" "$dest"

# LFS files are stored as pointers; this fetches the actual large objects
cd "$dest" && git lfs pull

test -d "$dest" || { echo "ERROR: $dest folder not found after clone" >&2; exit 1; }
test -f "$dest/אמא-אבא-עינת-נתן-ויובל-נתן/episodes.csv" || { echo "ERROR: episodes.csv missing in $dest" >&2; exit 1; }
ls "$dest"/אמא-אבא-עינת-נתן-ויובל-נתן/index/*.db >/dev/null 2>&1 || { echo "ERROR: no index/*.db in $dest" >&2; exit 1; }
echo "Data ready in $dest: $(ls "$dest"/אמא-אבא-עינת-נתן-ויובל-נתן/index/*.db | xargs -n1 basename | tr '\n' ' ')"