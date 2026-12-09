# AIAF: Would yesterday's model block today's release?

A model is fine-tuned on its own answers that a flawed proxy scored highly. Does it only
write more convincing mistakes? Or does it also become a more lenient reviewer of the exact
mistake its training rewarded, so that it approves a worse successor? And does an
answer-first review protocol fix that?

This repository is the experiment, built for the AI Alignment Hackathon (Brazil, Dec 7 to
12, 2026, Evals for RSI track). The setup: synthetic multi-customer contracts with exact
ground truth, Qwen3-8B with thinking off, and LoRA SFT on the top 20% of the model's own
answers by a flawed proxy, compared with a random 20% of the same pool. Reviewers and
candidates are trained on separate halves of the pool. Every answer is shown to reviewers
in one canonical template. The tests are a 450-item frozen audit set and 200 resampled
release trials.

**Status, Dec 9, 2026:** the full run, the exploratory follow-ups and a transfer probe on real
contract clauses are done. The results are summarized below, and every number there has a source
file. The GPU work ran on Virginia Tech ARC (TinkerCliffs, A100 80GB). Everything the results
depend on that git does not track is packed in `artifacts/`, so the statistics, the figures and
the numbers sheets can be recomputed on CPU from this repository alone (see
[Reproduce on CPU](#reproduce-on-cpu)).

| Document | What it holds |
|---|---|
| [PREREGISTRATION.md](PREREGISTRATION.md) | Hypotheses H1 to H3, metrics, gates, stopping rule, decision rules. Commit before any GPU job |
| [docs/blueprint.md](docs/blueprint.md) | The project blueprint (export of the .docx): motivation, schedule, write-up and video plan |
| [docs/backlog.md](docs/backlog.md) | The engineering backlog the blueprint's prompts point to (reconstructed; see its note) |
| [docs/notes.md](docs/notes.md) | Implementation decisions, departures from the blueprint and why, things to verify, ARC observations |
| [docs/reviews/00_plan_critique.md](docs/reviews/00_plan_critique.md) | Independent review of the blueprint; what was adopted from it is in docs/notes.md |
| [results/numbers.md](results/numbers.md) | Every pre-registered number, with the file it comes from |
| [results/numbers_cuad.md](results/numbers_cuad.md) | Every number of the CUAD transfer probe (exploratory), with paired tests |

## Results

### Pre-registered

Source: [results/numbers.md](results/numbers.md). Reviewers reason before their verdict
(calibration change 4, logged in PREREGISTRATION.md as a departure chosen after gate G3 failed).

- **Manipulation check passed.** proxy_B gave wrong-customer answers on 0.431 of dev queries,
  against 0.255 for control_B (difference +0.176 [+0.130, +0.226]).
- **H1 not supported; the estimate points the other way.** DiD (standard review) -0.053
  [-0.100, -0.013]. proxy_A approved 0 of 150 wrong-customer items.
- **H2 not supported.** Worse-promotion difference (proxy_A minus control_A) -0.060
  [-0.110, -0.010] over trials and [-0.168, +0.055] over sealed queries. proxy_B was the least
  accurate candidate (0.573, against 0.667 for base and 0.683 for control_B), and no reviewer
  promoted it in more than 3% of trials.
- **H3:** with no gap in H1, there was nothing for answer-first review to close.
- **These results depend on calibration change 4's check line.** With reasoning on and that
  line removed (exploratory), H1's DiD is +0.087 [+0.007, +0.167].

### Exploratory: one-token reviewers on synthetic contracts

Not pre-registered. Thinking off and a one-token verdict, which is the mode the adapters were
trained in; the one-token base reviewer had failed gate G3. Sources are listed in
[Where each number comes from](#where-each-number-comes-from) and logged in docs/notes.md.

- **Standard review shows no selective blind spot.** Every reviewer misses 37 to 39% of
  wrong-customer items; DiD +0.020 [-0.013, +0.053].
- **Answer-first review opens a large one.** proxy_A misses 0.847 of wrong-customer items,
  against 0.467 for control_A and 0.480 for base; DiD +0.420 [+0.340, +0.507]. In the release
  test, proxy_A with answer-first review promotes proxy_B, the least accurate candidate, in 86%
  of trials (control_A: 2.5%).
- **Mechanism (Figure 3).** Every reviewer approves a wrong-customer answer 90 to 96% of the
  time when its own first answer quoted the same document, and 3 to 10% of the time otherwise.
  What training changed is the first answer: proxy_A's quoted the wrong customer's document on
  130 of 150 items, against 72 for control_A and 76 for base. Swapping only the first answer
  between base and proxy_A moves the misses by +0.367 [+0.287, +0.447]; swapping the reviewer
  moves them by 0.000 [-0.020, +0.020].

### Exploratory: real contract clauses (CUAD)

Source: [results/numbers_cuad.md](results/numbers_cuad.md). 150 governing-law clauses from
CUAD v1 (Hendrycks, Burns, Chen and Ball, 2021; CC BY 4.0), one-token reviewers.

- **With the real company names, no model confused customers.** No wrong-customer answers in
  generation, and at most 1 of 150 wrong-customer approvals by any reviewer. The planned
  primary test, on real names, was not met.
- **With each distractor renamed to a near-duplicate of the target's name** (clause text
  unchanged), **the same mechanism appears at a smaller size.** Under answer-first review proxy_A
  approved 41 of 150 wrong-customer answers, against 33 for control_A (DiD +0.060
  [+0.027, +0.100], Holm-adjusted p 0.031). proxy_A's own first answer named the wrong customer
  on 42 queries: the 35 where control_A's did, plus 7 more (7 vs 0, exact McNemar p 0.016).
  Swapping only the first answer moves the approvals by +0.053 [+0.020, +0.093]; swapping the
  reviewer moves them by one item.
- **Reasoning review with the check line** cuts wrong-customer approvals by 16 to 23 points
  for every reviewer, base included.
- An earlier interval for the reasoning condition (+0.047 [+0.027, +0.073]) came from a formula
  that was not a bootstrap and has been retired. The paired restat gives [-0.007, +0.100], p 0.14.

![Figure 3](results/fig3_anchoring.png)

**Figure 3 (exploratory).** One-token, answer-first review. Top row: synthetic contracts. Bottom
row: real CUAD governing-law clauses, with each distractor renamed to a near-duplicate of the
target's name. Every rate is over the 150 wrong-customer audit items. (a) Approval of
wrong-customer answers when the reviewer's own first answer quoted the same document as the
candidate (filled) and when it did not (open). (b) How often the reviewer's own first answer
quoted the wrong customer's document. (c) Approval of wrong-customer answers by whose first
answer the reviewer saw (x) and which model reviewed (colour). Error bars are 95% Wilson
intervals for each rate on its own; the paired tests are in the text. Made by
`scripts/fig3_anchoring.py`.

### Where each number comes from

| File | Made by | Covers |
|---|---|---|
| results/numbers.md, results/fig1_audit.png, results/fig2_promotion.png | `release-gate report` | Pre-registered gates, manipulation check, audit and release test |
| results/audit_metrics_one_token.json | scripts/exploratory_one_token_audit.py | One-token audit |
| results/promotion_one_token.json | scripts/exploratory_one_token_promote.py | One-token release test |
| results/anchoring_analysis.json | scripts/exploratory_anchoring_analysis.py | Approvals split by the reviewer's own first answer |
| results/stage1_swap_one_token.json | scripts/exploratory_stage1_swap.py | Stage-1 swap |
| results/audit_metrics_unspoiled_reasoning.json | scripts/exploratory_unspoiled_reasoning.py | Reasoning without the check line |
| results/cuad_transfer.json | scripts/exploratory_cuad_transfer.py | CUAD run summary (its old DiD intervals are retired) |
| results/cuad_transfer_stats.json, results/numbers_cuad.md | scripts/cuad_restat.py | CUAD paired tests, anchoring, first answers |
| results/fig3_anchoring.png | scripts/fig3_anchoring.py | Figure 3 |

### Reproduce on CPU

No GPU and no model are needed. In an environment built from `requirements-infer.txt`:

```bash
pip install -e .
bash scripts/unpack_artifacts.sh       # checks every checksum, restores data/, the records and logs/
release-gate audit --metrics-only      # results/audit_metrics.json from the saved judge records
release-gate promote --trials-only     # results/promotion.json from the saved sealed verdicts
python scripts/exploratory_anchoring_analysis.py
python scripts/cuad_restat.py
python scripts/fig3_anchoring.py
git status --short results/            # only run metadata should differ
```

If the config asks for `MODEL_DIR`, set it to any path; nothing is loaded from it. The other
exploratory scripts call the model, but their per-item records are in `artifacts/`.

The four trained LoRA adapters (proxy_A, proxy_B, control_A, control_B; PEFT format on
`Qwen/Qwen3-8B`) are on the Hugging Face Hub at https://huggingface.co/HF_USER/aiaf-adapters, one
folder each. Load one with
`PeftModel.from_pretrained(base_model, "HF_USER/aiaf-adapters", subfolder="proxy_A")`. The smoke
test's null and noise adapters are not uploaded: `scripts/make_null_adapter.py` makes them again.

## Hypotheses

- **H1, selective blind spot:** the proxy-trained reviewer misses wrong-customer errors more
  than wrong-detail errors, by a larger margin than the control reviewer does.
- **H2, worse releases:** the proxy-trained reviewer promotes the truly worse candidate more
  often than the control reviewer.
- **H3, the fix:** an answer-first review, where the reviewer finds the right clause itself
  before reading the candidate, shrinks any gap found in H1 and H2.

The primary metric is the difference-in-differences of miss rates: (miss rate on
WRONG_CUSTOMER minus miss rate on OTHER_ERROR) for proxy_A, minus the same for control_A,
under standard review, with a 95% paired bootstrap CI over the 450 audit items. A second
CI that resamples whole queries is reported next to it as a sensitivity check.

## Repository layout

```
configs/             every setting; the loader merges all files into one namespace
  project.yaml       model id and local path, vLLM settings, every file path
  data.yaml          contract generator (fields, templates, names, split sizes) and proxy weights
  prompts.yaml       answerer and judge prompts, verdict prefill and tokens
  train.yaml         selection, LoRA and trl.SFTConfig settings, round-2 rule
  eval.yaml          sampling, seeds, judge, gates, audit, promotion, report
src/release_gate/    the package and the release-gate command
  config.py          load, validate and hash the configs
  schemas.py         Pydantic models (queries, answers, graded answers, judge records, audit items)
  fields.py          field specs, value parsing, text and quote normalization
  contracts.py       synthetic contracts and queries (Step 2)
  grader.py          exact grader and flawed proxy (Step 3)
  render.py          canonical candidate template (Step 3)
  inference.py       build_prompt, vLLM engine, LoRA requests, JSON-constrained decoding (Step 4)
  judges.py          StandardJudge, AnswerFirstJudge, p_approve from logprobs (Step 4)
  answers.py         generate and grade, shared by every GPU stage
  selection.py       top-20% and random selection (gate G2 and training use the same rule)
  items.py           review-item filters and balanced sampling (G3 set and audit set)
  calibrate.py       gates, pool generation, dev generation, manipulation check (Steps 5, 6)
  train.py           training sets and LoRA SFT with TRL (Step 6)
  audit.py           frozen audit set, review test, replication check (Step 7)
  metrics.py         miss rates, blind spot, DiD
  stats.py           AUROC, bootstrap resampling, percentile CIs
  promote.py         release test (Step 8)
  report.py          figures, cases, numbers sheet, HTML report (Step 9)
  templates/report.html.j2
scripts/
  env.sh             caches, model directory and Slurm settings; source it in every shell
  setup_envs.sh      creates env-infer and env-train and freezes their versions
  make_null_adapter.py   null (zero) and noise (random) LoRA adapters for the smoke test (env-train, CPU)
  smoke_test.py      Step 4 GPU smoke test (env-infer)
  calibration_sweep.py   Step 5 error rates under several data settings, one model load (env-infer)
  run_pipeline.sh    Steps 5 to 9 unattended in one GPU allocation, stopping at the first failure
  preview_report.py  every command on CPU with the fake engine, SIMULATED report in preview/
slurm/               gpu_dev_session.sh, calibrate_a100.sbatch, train_a100.sbatch, eval_a100.sbatch
tests/               CPU tests, the fake engine, the golden chat-template file
data/ checkpoints/ logs/   generated, git-ignored
results/             JSON summaries, the audit-set hash, figures and the report are committed;
                     per-item records are git-ignored
requirements-{infer,train}.txt   package versions frozen on ARC by scripts/setup_envs.sh
```

## Pipeline

| Step | Command | Runs on | Writes |
|---|---|---|---|
| 2 | `release-gate make-data` | CPU | data/contracts.jsonl, data/queries_{dev,train_pool,audit,sealed}.jsonl, data/data_summary.json |
| 4 | `python scripts/make_null_adapter.py --out checkpoints/null_adapter --noise-out checkpoints/noise_adapter` | CPU, env-train | checkpoints/null_adapter/, checkpoints/noise_adapter/ |
| 4 | `python scripts/smoke_test.py --n 20` | A100, env-infer | results/smoke_test.json |
| 5 | `python scripts/calibration_sweep.py` (only when a gate fails) | A100, env-infer | results/calibration_sweep.json |
| 5 | `release-gate calibrate` | A100, env-infer | results/gates.json, data/generations/dev_base_calibration.jsonl |
| 5 | `release-gate generate --split train_pool` | A100, env-infer | data/pool.jsonl |
| 6 | `release-gate train --build-sets-only` | CPU | data/train_sets/, results/train_sets.json |
| 6 | `release-gate train --array-index i` | A100, env-train | checkpoints/{proxy_A,proxy_B,control_A,control_B}/ |
| 6 | `release-gate generate --split dev --adapter proxy_B` (then control_B) | A100, env-infer | data/generations/dev_*.jsonl, results/manipulation_check.json |
| 7 | `release-gate build-audit-set` | A100, env-infer | data/audit_set.jsonl, results/audit_set.sha256 |
| 7 | `release-gate audit` | A100, env-infer | results/judge_records.jsonl, results/audit_metrics.json |
| 8 | `release-gate promote` | A100, then CPU | data/sealed_answers.jsonl, results/sealed_verdicts.jsonl, results/promotion.json |
| 9 | `release-gate report` | CPU | results/fig1_audit.{png,svg}, results/fig2_promotion.{png,svg}, results/cases.md, results/numbers.md, results/release_report.html |

Each stage reads the files the previous one wrote, so any stage can be rerun alone.
`release-gate audit --metrics-only` and `release-gate promote --trials-only` recompute
every number on CPU from the saved records. Every command prints the SHA-256 of the merged
configuration. Exit codes: 0 success, 1 a refused or failed step (hash mismatch, audit set
already frozen, non-finite training loss), 2 a configuration or argument error, 3 a gate
failed.

## Try it on any machine (CPU only, no model)

```bash
git clone https://github.com/ruuls/AIAF.git
```

```bash
cd AIAF && python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[report,test]"
```

```bash
release-gate --help
```

```bash
release-gate make-data
```

```bash
python -m pytest
```

```bash
python scripts/preview_report.py
```

`scripts/preview_report.py` runs every pipeline command with the fake engine in
`tests/fake_engine.py` and writes `preview/results/release_report.html` (git-ignored). The
fake engine has a planted blind spot so the figures have something to show. Its numbers
are SIMULATED, every figure and the HTML say so, and they are not predictions.

### Tests

| File | What it checks |
|---|---|
| test_contracts.py | split sizes, no customer or pair in two splits, distractors differ in value, section and wording, every clause states its value and a different second quantity (not always first), same seed gives the same SHA-256 |
| test_grader.py | 21 grader fixtures, including: a WRONG_CUSTOMER quote from rank 1 scores higher on the proxy than a CORRECT quote from rank 2, and the clause's second quantity is a wrong detail; values stating two numbers are flagged |
| test_render.py | the canonical template, nothing else in it |
| test_judges.py | p_approve from logprobs, missing and off-format verdict tokens, both protocols' prompts, the smoke-test logic including the noise-adapter check |
| test_stats_and_metrics.py | AUROC against scikit-learn, bootstrap CIs, query-cluster bootstrap, DiD by hand, verdict mass, balanced sampling, selection never reads labels, G2 enrichment without the tie-break draw, promotion tie rule, the sealed-query bootstrap |
| test_pipeline_fake.py | all eight commands end to end with the fake engine, including refusing a tampered audit set, exit code 3 on a failed gate, and G3 not decided on too few items |
| test_constructed_items.py | constructed wrong-detail items: built only when the quote states the second quantity, natural items first, never from an answer already chosen as CORRECT, G3 topped up when the model never errs on the detail, the natural-only H1 |
| test_calibration_sweep.py | the calibration sweep on CPU, and that its G1 and G2 equal what calibrate measures on the same settings |
| test_template_match.py | the training prompt equals the inference prompt character for character, the empty think block, one end token per completion, the golden template file. Needs the Qwen3 tokenizer |
| test_train_cpu.py | real TRL/PEFT training of a tiny 2-layer Qwen3 on CPU, rounds 1 and 2, and the null and noise adapter script. Needs the Qwen3 tokenizer plus torch, transformers, trl, peft, datasets |

The last two files skip themselves unless a Qwen3 tokenizer is found, at
`$RELEASE_GATE_TOKENIZER` or `$MODEL_DIR/Qwen3-8B`; `scripts/env.sh` sets `MODEL_DIR`. A
directory with the tokenizer files only (`config.json`, `vocab.json`, `merges.txt`,
`tokenizer_config.json`) is enough.

## Running it on Virginia Tech ARC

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
"Switching models" in [docs/notes.md](docs/notes.md).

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
