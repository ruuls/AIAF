# Artifacts

Everything the results depend on that git ignores, packed on 2026-12-09 from commit
`159680aaccd16cac47c8439ee7da46e12bd2eabe` so the numbers can be recomputed on CPU without the original cluster.

- `records.tar.gz`: every per-item record under `results/` (judge, replication, calibration,
  one-token, unspoiled-reasoning and CUAD records, sealed verdicts)
- `data.tar.gz`: `data/` (contracts, queries, generations, pool, training sets, audit and sealed
  sets, CUAD build), without the raw CUAD download; its hashes are in `results/cuad_transfer.json`
- `logs.tar.gz`: `logs/`
- `*.files.txt`: what each tarball holds
- `MANIFEST.sha256`: checksums of every whole tarball and every part

Files ending in `.part-NN` are pieces of one tarball, split to stay under GitHub's 100 MB limit.
The trained LoRA adapters are not here; see the Results section of the top-level README for where
they are kept.

Restore into the repo with `bash scripts/unpack_artifacts.sh`, then recompute on CPU:

    release-gate audit --metrics-only
    release-gate promote --trials-only
    python scripts/cuad_restat.py
