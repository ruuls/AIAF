#!/usr/bin/env bash
# Interactive single-A100 session (Step 4 smoke test, quick GPU checks).
# Usage, from the repo root:   source scripts/env.sh && bash slurm/gpu_dev_session.sh
# Partition and account come from scripts/env.sh (VERIFY them there with `sinfo -s`).
# VERIFY: TinkerCliffs may want a typed GPU request (for example --gres=gpu:a100:1);
# check ARC's Slurm docs and adjust --gres here and in slurm/*.sbatch.
set -euo pipefail
: "${RG_ACCOUNT:?source scripts/env.sh first}"
rg_check_slurm_placeholders
srun --partition="$RG_A100_DEV_PARTITION" --account="$RG_ACCOUNT" --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --pty bash -l
