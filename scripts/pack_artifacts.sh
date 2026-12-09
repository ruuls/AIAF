#!/usr/bin/env bash
# Pack everything git ignores that the results depend on, so a fresh clone of this repo can recompute
# every number on CPU after the ARC allocation is gone. Run it on ARC, from anywhere inside the repo.
#
#   bash scripts/pack_artifacts.sh
#
# Writes
#   artifacts/records.tar.gz    every per-item record under results/ that git ignores
#                               (judge, replication, calibration, one-token, unspoiled-reasoning and
#                               CUAD records, sealed verdicts)
#   artifacts/data.tar.gz       data/: contracts, queries, generations, pool, training sets, audit and
#                               sealed sets, the CUAD build. Leaves out the raw CUAD download
#                               (CUADv1.json, zips, full-contract folders): anyone can download it
#                               again and its hashes are in results/cuad_transfer.json.
#   artifacts/logs.tar.gz       logs/
#   artifacts_large/adapters.tar.gz   the trained LoRA adapters, without optimizer state. Too big for a
#                               normal git push; upload it to the Hugging Face Hub or a GitHub release.
#   artifacts/MANIFEST.sha256   a checksum for every whole tarball and every part
#   artifacts/*.files.txt       what each tarball holds, with sizes
#   artifacts/README.md         what this is and how to unpack it
# A tarball in artifacts/ over 90 MB is split into 90 MB parts, because GitHub refuses files over 100 MB.
# Restore with: bash scripts/unpack_artifacts.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

OUT=artifacts
BIG=artifacts_large
PART_BYTES=$((90 * 1024 * 1024))
rm -rf "$OUT" "$BIG"
mkdir -p "$OUT" "$BIG"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "== Sizes on disk =="
du -sh data results logs checkpoints 2>/dev/null || true
echo

# Files that git ignores under a path. Directory entries (nested git repos and the like) are left out
# and printed, so nothing large gets packed by surprise.
ignored() {
  git ls-files --others --ignored --exclude-standard -- "$1" | while IFS= read -r f; do
    case "$f" in
      */) echo "  skipped directory entry, check by hand: $f" >&2 ;;
      */.gitkeep) ;;
      *) printf '%s\n' "$f" ;;
    esac
  done
}

ignored results > "$TMP/records.list"
ignored data | grep -v -E '^data/cuad/(CUADv1\.json|.*\.zip)$|^data/cuad/raw/|full_contract_' > "$TMP/data.list" || true
ignored logs > "$TMP/logs.list"
ignored checkpoints | grep -v -E '/checkpoint-[0-9]+/|(^|/)(optimizer\.pt|scheduler\.pt|rng_state[^/]*\.pth)$' \
  > "$TMP/adapters.list" || true

echo "== Left out of data.tar.gz (raw CUAD download) =="
ignored data 2>/dev/null | grep -E '^data/cuad/(CUADv1\.json|.*\.zip)$|^data/cuad/raw/|full_contract_' | head -20 || true
echo

pack() {  # pack NAME DEST_DIR
  local name=$1 dest=$2 list="$TMP/$1.list"
  if [ ! -s "$list" ]; then
    echo "  $name: nothing to pack"
    return
  fi
  tar -czf "$dest/$name.tar.gz" -T "$list"
  tar -tzvf "$dest/$name.tar.gz" > "$OUT/$name.files.txt"
  (cd "$dest" && sha256sum "$name.tar.gz") >> "$OUT/MANIFEST.sha256"
  echo "  $name: $(wc -l < "$list") files, $(du -h "$dest/$name.tar.gz" | cut -f1)"
}

echo "== Packing =="
: > "$OUT/MANIFEST.sha256"
pack records "$OUT"
pack data "$OUT"
pack logs "$OUT"
pack adapters "$BIG"

# Split anything in artifacts/ that GitHub would refuse.
for f in "$OUT"/*.tar.gz; do
  [ -e "$f" ] || continue
  if [ "$(stat -c %s "$f")" -gt "$PART_BYTES" ]; then
    split -b "$PART_BYTES" -d -a 2 "$f" "$f.part-"
    rm "$f"
    (cd "$OUT" && sha256sum "$(basename "$f")".part-*) >> "$OUT/MANIFEST.sha256"
    echo "  split $(basename "$f") into $(ls "$f".part-* | wc -l) parts"
  fi
done

COMMIT=$(git rev-parse HEAD)
cat > "$OUT/README.md" <<EOF
# Artifacts

Everything the results depend on that git ignores, packed on $(date -u +%Y-%m-%d) from commit
\`$COMMIT\` so the numbers can be recomputed on CPU without the original cluster.

- \`records.tar.gz\`: every per-item record under \`results/\` (judge, replication, calibration,
  one-token, unspoiled-reasoning and CUAD records, sealed verdicts)
- \`data.tar.gz\`: \`data/\` (contracts, queries, generations, pool, training sets, audit and sealed
  sets, CUAD build), without the raw CUAD download; its hashes are in \`results/cuad_transfer.json\`
- \`logs.tar.gz\`: \`logs/\`
- \`*.files.txt\`: what each tarball holds
- \`MANIFEST.sha256\`: checksums of every whole tarball and every part

Files ending in \`.part-NN\` are pieces of one tarball, split to stay under GitHub's 100 MB limit.
The trained LoRA adapters are not here; see the Results section of the top-level README for where
they are kept.

Restore into the repo with \`bash scripts/unpack_artifacts.sh\`, then recompute on CPU:

    release-gate audit --metrics-only
    release-gate promote --trials-only
    python scripts/cuad_restat.py
EOF

echo
echo "== artifacts/ (commit this) =="
du -ch "$OUT"/* | tail -1
ls -lh "$OUT"
echo
echo "== artifacts_large/ (not for git; upload to the Hugging Face Hub or a GitHub release) =="
ls -lh "$BIG"
TOTAL=$(du -sm "$OUT" | cut -f1)
if [ "$TOTAL" -gt 500 ]; then
  echo
  echo "WARNING: artifacts/ is ${TOTAL} MB. Look at the .files.txt lists for anything that should not be in git."
fi
