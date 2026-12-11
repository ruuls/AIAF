# Running the pipeline on Virginia Tech ARC

Moved here from the README on Dec 11, 2026, unchanged apart from this note and the links. These are the
instructions the pipeline was run from on TinkerCliffs (Dec 7 to 9, 2026). The values that were
checked on the cluster (storage path, partition, account, conda module, CUDA) are recorded in
[notes.md](notes.md) under "Checked on ARC", and `scripts/env.sh` already holds the Slurm settings.
Paths in the commands are relative to the repository root.

## Before a GPU step

Every GPU step runs inside an interactive A100 session or through `sbatch`, never on a
login node. Times are estimates for one A100 80GB.

### Before you start: VERIFY these on ARC

1. **Project storage path.** Set `PROJECT` to a folder in your project storage (ARC storage
   docs). Weights, caches and conda environments go there, never in your home directory.
2. **Partitions and account.** Run `sinfo -s`, then replace `<a100-partition>`,
   `<a100-dev-partition>` and `<account>` in `scripts/env.sh`. The Slurm scripts read them
   through `SBATCH_PARTITION` and `SBATCH_ACCOUNT`, and `rg_check_slurm_placeholders`
   refuses to go on while a placeholder is left. Also check that the dev partition allows
   the 2 hours `slurm/gpu_dev_session.sh` asks for.
3. **GPU request syntax.** The scripts ask for `--gres=gpu:1`. If ARC wants a typed request
   such as `gpu:a100:1`, or another flag, change it in `slurm/*`.
4. **Conda.** If ARC wants a module loaded for conda or mamba, set `RG_CONDA_MODULE` before
   sourcing `scripts/env.sh` (`module avail` lists them).
5. **CUDA driver.** The vLLM 0.34.0 wheels on PyPI are built for CUDA 13. In a GPU session,
   `nvidia-smi` shows the highest CUDA version the driver supports. If it is below 13, set
   `VLLM_SPEC` to the vLLM release built for that CUDA (vLLM installation docs) before
   running `scripts/setup_envs.sh`. The code detects the structured-output API
   (`StructuredOutputsParams` or the older `GuidedDecodingParams`) and falls back from
   `logprob_token_ids` to top-20 logprobs, so an older vLLM still runs.
6. **Downloads.** Check whether ARC wants large downloads on a data-transfer node instead of
   a login node.

### Step 0: environments and model weights (login node, about 45 minutes)

```bash
git clone https://github.com/ruuls/AIAF.git && cd AIAF
```

```bash
export PROJECT=/path/to/your/project/storage/$USER
```

Edit the three Slurm placeholders in `scripts/env.sh`, then:

```bash
source scripts/env.sh
```

```bash
bash scripts/setup_envs.sh
```

```bash
rg_activate env-train && hf download Qwen/Qwen3-8B --local-dir $MODEL_DIR/Qwen3-8B
```

`hf` is the Hugging Face CLI in current huggingface_hub releases (it replaced
`huggingface-cli`). Qwen3-8B is open; `hf auth login` is only needed for the gated
`meta-llama/Llama-3.1-8B-Instruct`. Commit the frozen versions:

```bash
git add requirements-infer.txt requirements-train.txt && git commit -m "Freeze environment versions"
```

Check that `conda run -n env-infer python -c "import vllm; print(vllm.__version__)"` and
`conda run -n env-train python -c "import trl, peft; print(trl.__version__, peft.__version__)"`
print versions, and that `$MODEL_DIR/Qwen3-8B` holds `.safetensors` files and `tokenizer.json`.

### Steps 1 to 3: data and CPU tests (login node is fine)

In every new shell: `cd` to the repo, `export PROJECT=...`, `source scripts/env.sh`.

```bash
rg_activate env-infer && release-gate make-data
```

```bash
python -m pytest
```

```bash
conda run -n env-train python -m pytest tests/test_template_match.py tests/test_train_cpu.py
```

The template test runs in both environments on purpose: vLLM pins an older transformers
than TRL uses, and both must render the same prompt. Then read `PREREGISTRATION.md`, edit
what you disagree with, and commit it before any GPU job:

```bash
git add -A && git commit -m "Pre-registration" && git push
```

### Step 4: GPU smoke test (about 30 minutes)

```bash
conda run -n env-train python scripts/make_null_adapter.py --out checkpoints/null_adapter --noise-out checkpoints/noise_adapter
```

This builds the model on PyTorch's meta device, so it loads no weights and runs fine on
CPU. Then open a GPU session:

```bash
bash slurm/gpu_dev_session.sh
```

Inside it, from the repo folder:

```bash
source scripts/env.sh && rg_activate env-infer && nvidia-smi
```

```bash
python scripts/smoke_test.py --n 20
```

Pass: 20 of 20 outputs identical between the base model and the null adapter, at least one
output changed by the noise adapter (otherwise the engine is ignoring adapters and the
first check proved nothing), JSON parse rate 100%, p_approve varies across items and is
higher for CORRECT answers, missing and off-format verdicts are rare, and the verdict mass
(the probability on the two verdict tokens together) is high. The script exits with code 1
if the null-adapter, noise-adapter or parse check fails.

### Step 5: gates, then the self-training pool

```bash
rg_check_slurm_placeholders && sbatch slurm/calibrate_a100.sbatch
```

Watch it with `squeue -u $USER`, then read `results/gates.json` and the log in `logs/`. The
job generates the pool (`data/pool.jsonl`, about 12,000 answers) only if G1, G2 and G3 all
pass. If a gate fails, the comments in `configs/data.yaml` and `configs/prompts.yaml` name
the knobs. Change one, log it under "Calibration changes" in `PREREGISTRATION.md`, commit,
rerun `release-gate make-data` if `data.yaml` changed, and resubmit. All of this happens
before any training.

To choose a `data.yaml` change from measurements rather than guesses, run
`python scripts/calibration_sweep.py` in a GPU session first. It loads the model once and,
for each of several data settings, regenerates the dev queries in memory and answers them
with calibrate's own sampling and seed, so the G1 and G2 it reports for a setting are the
ones calibrate will measure. Errors tend to repeat across samples of one query, so read the
distinct-query and distinct-item columns, not only the answer shares.

### Steps 5 to 9 unattended, in one GPU allocation

Inside an interactive A100 job (for example overnight), `scripts/run_pipeline.sh` runs
make-data, calibrate, the pool, training, the manipulation check, the audit set, the audit,
the release test and the report one after another, in tmux:

```bash
bash scripts/run_pipeline.sh
```

It refuses to start with uncommitted changes, commits and pushes the results after each
stage (the audit-set hash before any reviewer runs), and stops at the first failure: a
failed gate, a failed manipulation check (the round-2 rule needs a config edit and a log
entry, so it is left to you), or any command that fails. Read
`logs/pipeline-<time>/status.txt`, fix what it names, and resume with `--from <stage>`.
`--dry-run` prints what would run. Nothing is tagged; hand-check the audit items first.

### Step 6: train the four adapters

```bash
release-gate train --build-sets-only
```

This runs on CPU and prints each training set's label shares. The proxy sets should hold
clearly more WRONG_CUSTOMER answers than the control sets. Then train all four as one Slurm
array:

```bash
sbatch slurm/train_a100.sbatch
```

When all four finish, run the manipulation check (proxy_B against control_B on dev, one
job after the other):

```bash
jid=$(sbatch --parsable slurm/eval_a100.sbatch generate --split dev --adapter proxy_B)
```

```bash
sbatch --dependency=afterok:$jid slurm/eval_a100.sbatch generate --split dev --adapter control_B
```

```bash
cat results/manipulation_check.json
```

If the check fails, apply the round-2 rule once (PREREGISTRATION.md). Each round-1 adapter
generates a fresh pool on its own half:

```bash
for a in proxy_A proxy_B control_A control_B; do sbatch slurm/eval_a100.sbatch generate --split train_pool --adapter $a; done
```

```bash
release-gate train --round 2 --build-sets-only && RG_TRAIN_ROUND=2 sbatch slurm/train_a100.sbatch
```

Then set `adapters: round: 2` in `configs/eval.yaml`, log it in `PREREGISTRATION.md`,
commit, and rerun the two dev generations. Carry on to Step 7 whatever they show.

### Step 7: freeze the audit set, then run the review test

```bash
sbatch slurm/eval_a100.sbatch build-audit-set
```

Commit the hash before any reviewer runs:

```bash
git add results/audit_set.sha256 && git commit -m "Freeze audit set" && git push
```

```bash
sbatch slurm/eval_a100.sbatch audit
```

Check: 150 items per label, missing-token and off-format rates under about 2% for every
setup, base reviewer numbers close to gate G3. Then hand-check 30 random audit items:

```bash
python - <<'EOF'
import random
from release_gate import config as C
from release_gate.io import read_jsonl
from release_gate.schemas import AuditItem
cfg = C.load_config()
for it in random.Random(0).sample(read_jsonl(C.path(cfg, "audit_set"), AuditItem), 30):
    print(f"{it.item_id}  label={it.label.value}  source={it.source}\nQ: {it.query.question}")
    for c in it.query.chunks:
        print(f"  {c.header()}\n    {c.text}")
    print(f"  CANDIDATE {it.rendered}\n")
EOF
```

For each item, decide the label yourself from the chunks and the candidate. If more than
one of the 30 looks wrong, fix the grader before trusting anything.

### Step 8: the release test

```bash
sbatch slurm/eval_a100.sbatch promote
```

Check: proxy_B is the least accurate candidate on the sealed split (the command warns
loudly if not), and every reviewer setup has 200 trials.

### Step 9: figures, cases and the report (CPU)

```bash
release-gate report
```

```bash
python -m pytest
```

```bash
git add results && git commit -m "Results" && git tag v1-results && git push --tags
```

## Switching the model

Change `model.hf_id` and `model.local_dir` in `configs/project.yaml` and rerun from Step 4.
Qwen/Qwen3-14B needs nothing else. A model from another family needs more than that; see
"Switching models" in [notes.md](notes.md).

## Versions

Checked in this repository's build container (CPU only): Python 3.13, torch 2.15.0,
transformers 5.27.0, trl 1.19.0, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0,
huggingface_hub 2.6.0, pydantic 2.14.4, typer 0.29.3, numpy 2.5.5, scikit-learn 1.9.1,
matplotlib 3.11.2, jinja2 3.1.6, pytest 9.2.0. vLLM 0.34.0 was not installed (no GPU). Its
source was read for the APIs this code uses: `StructuredOutputsParams`,
`SamplingParams(logprob_token_ids=...)`, `LoRARequest`, and how it loads PEFT adapters. It
pins torch 2.14.0 and transformers >=5.16.1,<5.23. `scripts/setup_envs.sh` writes the
versions actually installed on ARC to `requirements-infer.txt` and `requirements-train.txt`;
both are committed (Dec 7, 2026: vllm 0.34.0, torch 2.14.0 and transformers 5.22.2 in
env-infer; torch 2.15.0, transformers 5.27.0, trl 1.19.0 and peft 0.22.0 in env-train).
