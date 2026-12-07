#!/usr/bin/env bash
# Step 0: create the two conda environments and freeze their exact versions.
#
#   env-infer  vLLM for generation, reviewing, gates, audit and promotion (Steps 4, 5, 7, 8)
#   env-train  torch + transformers + TRL + PEFT for LoRA training (Step 6)
#
# They are separate because vLLM pins its own torch and transformers versions (vLLM 0.34.0
# pins torch 2.14.0 and transformers >=5.16.1,<5.23), while TRL and PEFT track the latest.
# tests/test_template_match.py checks that both render prompts identically.
#
# Usage, from the repo root on a login node (no GPU needed to install):
#   source scripts/env.sh
#   bash scripts/setup_envs.sh
#
# Settings you can override:
#   PYTHON_VERSION   default 3.12
#   VLLM_SPEC        default "vllm==0.34.0". VERIFY: vLLM 0.34.0 wheels on PyPI are built
#                    for CUDA 13, which needs an NVIDIA driver that supports CUDA 13
#                    (check `nvidia-smi` in a GPU session). If ARC's driver is older, pick
#                    the vLLM release and wheel built for that CUDA version from the vLLM
#                    installation docs and set VLLM_SPEC accordingly.
#   TORCH_INDEX_URL  optional extra pip index for env-train's torch build (the PyTorch
#                    "Get Started" selector gives one per CUDA version). Empty = PyPI wheel.
set -euo pipefail

if [ -z "${CONDA_ENVS_PATH:-}" ]; then
  echo "source scripts/env.sh first (it sets PROJECT, CONDA_ENVS_PATH and the caches)" >&2
  exit 1
fi
command -v conda >/dev/null 2>&1 || { echo "conda not found; see RG_CONDA_MODULE in scripts/env.sh" >&2; exit 1; }

cd "$(dirname "$0")/.."
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
VLLM_SPEC="${VLLM_SPEC:-vllm==0.34.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

create_env() {
  local name="$1"
  if conda env list | awk '{print $1}' | grep -qx "$name"; then
    echo "conda env $name exists; installing into it"
  else
    conda create -y -n "$name" "python=$PYTHON_VERSION" pip
  fi
}

echo "=== env-infer: $VLLM_SPEC ==="
create_env env-infer
conda run -n env-infer python -m pip install --upgrade pip
conda run -n env-infer python -m pip install "$VLLM_SPEC"
conda run -n env-infer python -m pip install "pydantic>=2" pyyaml typer rich numpy pandas scikit-learn \
  matplotlib jinja2 pytest
conda run -n env-infer python -m pip install --no-deps -e .
conda run -n env-infer python -m pip freeze --exclude-editable > requirements-infer.txt

echo "=== env-train: torch, transformers, trl, peft ==="
create_env env-train
conda run -n env-train python -m pip install --upgrade pip
if [ -n "$TORCH_INDEX_URL" ]; then
  conda run -n env-train python -m pip install torch --index-url "$TORCH_INDEX_URL"
else
  conda run -n env-train python -m pip install torch
fi
conda run -n env-train python -m pip install transformers trl peft datasets accelerate safetensors \
  "pydantic>=2" pyyaml typer rich numpy matplotlib jinja2 pytest scikit-learn
conda run -n env-train python -m pip install --no-deps -e .
conda run -n env-train python -m pip freeze --exclude-editable > requirements-train.txt

echo "=== versions ==="
conda run -n env-infer python -c "import vllm, transformers, torch; print('env-infer: vllm', vllm.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__, '| CUDA build', torch.version.cuda)"
conda run -n env-train python -c "import trl, peft, transformers, torch; print('env-train: trl', trl.__version__, '| peft', peft.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "Wrote requirements-infer.txt and requirements-train.txt. Commit them."
