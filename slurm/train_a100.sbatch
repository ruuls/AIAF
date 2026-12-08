#!/usr/bin/env bash
# Step 6: train the four LoRA adapters as one Slurm array.
# Array index -> adapter comes from train.array_order in configs/train.yaml:
#   0 proxy_A, 1 proxy_B, 2 control_A, 3 control_B
# Usage, from the repo root:
#   source scripts/env.sh && sbatch slurm/train_a100.sbatch
# Round-2 rule (Task 6, at most once, after `release-gate generate --split train_pool --adapter <name>`):
#   sbatch --export=ALL,RG_TRAIN_ROUND=2 slurm/train_a100.sbatch
# Partition and account are filled in below; SBATCH_PARTITION and SBATCH_ACCOUNT from
# scripts/env.sh still override them (see slurm/calibrate_a100.sbatch).
#SBATCH --job-name=rg-train
#SBATCH --partition=a100_normal_q
#SBATCH --account=patdmlab
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/env.sh
rg_activate env-train
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
release-gate train --array-index "${SLURM_ARRAY_TASK_ID:?run this as a Slurm array}" --round "${RG_TRAIN_ROUND:-1}"
