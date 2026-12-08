# Environment for every shell, Slurm job and VS Code terminal that works on this project.
# Usage (from the repo root):   source scripts/env.sh
#
# Set PROJECT to a folder in your ARC project storage before sourcing, or edit the default
# below once. Everything large (model weights, Hugging Face cache, conda environments, pip
# and compiler caches) goes under $PROJECT, never under your home directory, whose quota
# is small.
#
#   export PROJECT=/path/to/your/project/storage/$USER    # VERIFY the path in ARC's storage docs

if [ -z "${PROJECT:-}" ]; then
  echo "scripts/env.sh: set PROJECT to your ARC project storage folder first, e.g." >&2
  echo "  export PROJECT=/path/to/project/storage/\$USER && source scripts/env.sh" >&2
  return 1 2>/dev/null || exit 1
fi

export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- Caches and model storage -------------------------------------------------------
export HF_HOME="$PROJECT/hf_cache"                 # Hugging Face hub cache and token
export MODEL_DIR="$PROJECT/models"                 # configs/project.yaml reads ${MODEL_DIR}/Qwen3-8B
export VLLM_CACHE_ROOT="$PROJECT/cache/vllm"       # vLLM compile cache
export VLLM_USE_FLASHINFER_SAMPLER=0   # env-infer: nvcc 13.5 vs CUDA headers 13.0, FlashInfer can't JIT its sampler (docs/notes.md)
export TRITON_CACHE_DIR="$PROJECT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT/cache/torchinductor"
export PIP_CACHE_DIR="$PROJECT/cache/pip"
export CONDA_PKGS_DIRS="$PROJECT/conda/pkgs"
export CONDA_ENVS_PATH="$PROJECT/conda/envs"       # env-infer and env-train live here
mkdir -p "$HF_HOME" "$MODEL_DIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
         "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH"

# --- Slurm (checked on TinkerCliffs, Dec 7, 2026; see docs/notes.md) -------------------
# `sinfo -s` lists no separate A100 dev partition, so both use a100_normal_q.
# `sacctmgr show assoc user=$USER` gives account patdmlab with the tc_a100_* QOS.
export RG_A100_PARTITION="a100_normal_q"           # A100 80GB nodes tc-dgx[001-010], tc-gpu[001-004]
export RG_A100_DEV_PARTITION="a100_normal_q"       # no dev partition on TinkerCliffs
export RG_ACCOUNT="patdmlab"                       # Slurm allocation account
# sbatch reads these two variables and they override the #SBATCH lines in slurm/*.sbatch.
export SBATCH_PARTITION="$RG_A100_PARTITION"
export SBATCH_ACCOUNT="$RG_ACCOUNT"

rg_check_slurm_placeholders() {
  case "$RG_A100_PARTITION$RG_A100_DEV_PARTITION$RG_ACCOUNT" in
    *"<"*) echo "Edit the Slurm placeholders in scripts/env.sh (see sinfo -s) before submitting jobs." >&2; return 1 ;;
  esac
}

# --- Conda ----------------------------------------------------------------------------
# VERIFY: if ARC wants a module loaded to get conda or mamba, set RG_CONDA_MODULE to its
# name (see `module avail` and ARC's software docs) before sourcing this file.
if [ -n "${RG_CONDA_MODULE:-}" ] && command -v module >/dev/null 2>&1; then
  module load "$RG_CONDA_MODULE"
fi

# rg_activate env-infer | env-train
rg_activate() {
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found; set RG_CONDA_MODULE or install Miniforge under \$PROJECT" >&2
    return 1
  fi
  eval "$(conda shell.bash hook)"
  conda activate "$1"
}
