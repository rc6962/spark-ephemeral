#!/bin/bash
# Helper script to publish spark-ephemeral to GitHub and trigger the ARM64 GHCR workflow.
# Pass VISIBILITY=public (default, zero-auth Vast pulls) or VISIBILITY=private.
set -euo pipefail

REPO_NAME="${REPO_NAME:-rc6962/spark-ephemeral}"
VISIBILITY="${VISIBILITY:-public}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$VISIBILITY" != "public" ] && [ "$VISIBILITY" != "private" ]; then
  echo "VISIBILITY must be 'public' or 'private' (got '$VISIBILITY')" >&2
  exit 1
fi

cd "$ROOT_DIR"

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ERROR: Uncommitted changes in $ROOT_DIR. Commit or stash first." >&2
  exit 1
fi

if ! gh repo view "$REPO_NAME" >/dev/null 2>&1; then
  echo "Creating GitHub repository $REPO_NAME (--$VISIBILITY)..."
  gh repo create "$REPO_NAME" "--$VISIBILITY" --source=. --remote=origin --push
else
  echo "Repository $REPO_NAME exists; pushing main..."
  git push -u origin main
fi

echo "Triggering build-ghcr.yml ARM64 build..."
gh workflow run build-ghcr.yml --repo "$REPO_NAME" --ref main
echo "Done. Watch progress with: gh run watch --repo $REPO_NAME"
