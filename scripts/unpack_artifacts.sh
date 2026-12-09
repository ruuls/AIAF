#!/usr/bin/env bash
# Restore what scripts/pack_artifacts.sh packed: checks every checksum, rejoins split parts, and
# extracts into the repo without overwriting files that already exist.
#
#   bash scripts/unpack_artifacts.sh            # records, data, logs from artifacts/
#   bash scripts/unpack_artifacts.sh adapters   # also artifacts_large/adapters.tar.gz, once downloaded
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

A=artifacts
BIG=artifacts_large
[ -f "$A/MANIFEST.sha256" ] || { echo "No $A/MANIFEST.sha256. Nothing to unpack."; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

names=(records data logs)
[ "${1:-}" = "adapters" ] && names+=(adapters)

for name in "${names[@]}"; do
  dir=$A
  [ "$name" = adapters ] && dir=$BIG
  whole="$dir/$name.tar.gz"
  if ls "$whole".part-* >/dev/null 2>&1; then
    (cd "$dir" && grep -E " $name\.tar\.gz\.part-[0-9]+$" "$OLDPWD/$A/MANIFEST.sha256" | sha256sum -c --quiet -)
    cat "$whole".part-* > "$TMP/$name.tar.gz"
    whole="$TMP/$name.tar.gz"
  elif [ ! -f "$whole" ]; then
    echo "  $name: not found in $dir, skipped"
    continue
  fi
  expected=$(grep -E " $name\.tar\.gz$" "$A/MANIFEST.sha256" | cut -d' ' -f1)
  actual=$(sha256sum "$whole" | cut -d' ' -f1)
  if [ "$expected" != "$actual" ]; then
    echo "  $name: checksum mismatch (expected $expected, got $actual). Stopping."
    exit 1
  fi
  tar -xzf "$whole" --skip-old-files
  echo "  $name: checksum OK, extracted"
done
echo "Done. Recompute on CPU with: release-gate audit --metrics-only; release-gate promote --trials-only; python scripts/cuad_restat.py"
