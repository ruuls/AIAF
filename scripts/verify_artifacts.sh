#!/usr/bin/env bash
# Before the cluster is gone: check that a fresh clone of the pushed repo, plus artifacts/, reproduces
# the committed results on CPU. Run it after pushing the artifacts commit. Your working copy is untouched.
#
#   bash scripts/verify_artifacts.sh            # clones the origin remote
#   bash scripts/verify_artifacts.sh <git-url>
#
# Prints which results files changed after recomputing. Changes in run metadata (a timestamp, a commit
# hash, an "uncommitted changes" note) are expected; any changed number is not.
set -euo pipefail
REPO_ROOT=$(git rev-parse --show-toplevel)
URL=${1:-$(git -C "$REPO_ROOT" remote get-url origin)}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

git clone -q --depth 1 "$URL" "$WORK/repo"
cd "$WORK/repo"
unset RELEASE_GATE_CONFIG_DIR
export MODEL_DIR=${MODEL_DIR:-/nonexistent}          # no model is loaded; the config only needs the name
export PYTHONPATH="$WORK/repo/src${PYTHONPATH:+:$PYTHONPATH}"   # this clone's code, not an installed copy

bash scripts/unpack_artifacts.sh
python -m release_gate.cli audit --metrics-only
python -m release_gate.cli promote --trials-only
python scripts/cuad_restat.py

echo
echo "== results/ files that differ from the commit after recomputing =="
git status --short results/
git diff --stat results/
echo "(Look inside any changed file with: git diff results/<file>. Only metadata lines may differ.)"
