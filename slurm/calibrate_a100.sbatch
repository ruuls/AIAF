#!/usr/bin/env bash
# Step 5: go/no-go gates on dev, then the self-training pool, but only if every gate passed.
# Usage, from the repo root:   source scripts/env.sh && sbatch slurm/calibrate_a100.sbatch
# The partition and account lines below are placeholders on purpose: SBATCH_PARTITION and
# SBATCH_ACCOUNT from scripts/env.sh override them (VERIFY those values with `sinfo -s`).
#SBATCH --job-name=rg-calibrate
#SBATCH --partition=<a100-partition>
#SBATCH --account=<account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/env.sh
rg_activate env-infer
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
status=0
release-gate calibrate || status=$?
if [ "$status" -ne 0 ]; then
  echo "release-gate calibrate exited with $status (3 means a gate failed). The pool was not generated."
  echo "Calibrate as Step 5 says, log the change in PREREGISTRATION.md, and resubmit."
  exit "$status"
fi
release-gate generate --split train_pool
