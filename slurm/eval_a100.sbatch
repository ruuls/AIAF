#!/usr/bin/env bash
# Any GPU stage in env-infer: the arguments are passed to release-gate.
# Usage, from the repo root (after source scripts/env.sh):
#   sbatch slurm/eval_a100.sbatch generate --split dev --adapter proxy_B --n 4
#   sbatch slurm/eval_a100.sbatch build-audit-set
#   sbatch slurm/eval_a100.sbatch audit
#   sbatch slurm/eval_a100.sbatch promote
# Partition and account are filled in below; SBATCH_PARTITION and SBATCH_ACCOUNT from
# scripts/env.sh still override them (see slurm/calibrate_a100.sbatch). A longer limit:
#   sbatch --time=06:00:00 slurm/eval_a100.sbatch audit
#SBATCH --job-name=rg-eval
#SBATCH --partition=a100_normal_q
#SBATCH --account=patdmlab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
if [ "$#" -eq 0 ]; then
  echo "usage: sbatch slurm/eval_a100.sbatch <release-gate command> [options]" >&2
  exit 2
fi
source scripts/env.sh
rg_activate env-infer
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "release-gate $*"
release-gate "$@"
