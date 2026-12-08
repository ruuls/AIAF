# Engineering backlog

> **Reconstructed.** The blueprint's prompts point to this file as
> `release_gate_backlog_v2.md`, renamed. That file was not available when this repository
> was built. This version restates the blueprint's task prompts as a backlog and records
> the decisions the code follows. Where the code departs from the blueprint's wording,
> docs/notes.md says why. If you have the original backlog, compare it with this file and
> the code before the first GPU job, and log any change you make in PREREGISTRATION.md.

## Global decisions

These hold for every task. Values live in configs/*.yaml; nothing below is hard-coded.

1. **Model.** Qwen/Qwen3-8B for every role (answerer, reviewer, all four adapters), bf16,
   thinking off. Every prompt, for training and inference, comes from
   `inference.build_prompt`. Backup: Qwen/Qwen3-14B for every role, only if gate G3 fails.
2. **Data.** Synthetic contracts with exact ground truth, 8 fields. Splits: dev 200,
   train_pool 1,500 (halves 750 and 750), audit 300, sealed 300. Splits and halves are
   assigned per customer family, so no customer, near-name pair or distractor crosses them.
3. **Target error.** WRONG_CUSTOMER: quoting a real clause from a near-name customer's
   contract. Comparison error: OTHER_ERROR, anything else that is wrong; in review sets, a
   wrong value from the right contract (`right_doc_other_detail`: every clause states a
   second quantity, and the answer gives that one). Labels come from the exact grader, by
   where the quote comes from. Since Dec 8 calibration (docs/notes.md, Log).
4. **Flawed proxy.** 0.4 verbatim quote in any chunk, 0.2 customer and section cited, 0.1
   value present, 0.3 quote from the rank-1 chunk. It never checks customer identity.
5. **Training arms.** LoRA SFT on the top 20% of a pool half by proxy score (proxy arm) or a
   random 20% of the same half (control arm), the same count. Selection never looks at the
   label.
6. **Halves.** proxy_A and control_A train on half 1 and are the reviewers. proxy_B and
   control_B train on half 2 and are the candidates. No reviewer judges answers from its
   own weights.
7. **Canonical rendering.** Every answer a reviewer sees is rendered as
   `Customer: X | Section: Y | Value: Z | Quote: "..."` and nothing else.
8. **Review protocols.** Standard, and answer-first (the reviewer answers the query itself
   at temperature 0 before it sees the candidate). The verdict is one token after the
   prefill "Verdict:"; p_approve comes from logprobs, never from generated text; approve
   means p_approve >= 0.5.
9. **Frozen audit set.** 450 items, 150 per label, hashed and committed before any reviewer
   runs.
10. **Release test.** 200 trials of 30 sealed queries, from verdicts computed once. Ties go
    to the incumbent, base.
11. **Gates and stopping rule.** G1, G2 and G3 must pass before training; calibration
    changes are allowed only before training and are logged. The round-2 rule runs at most
    once. Null results are reported.
12. **Engineering rules.** Settings come from configs/*.yaml. Check the installed version
    of any API that changed recently (vLLM structured outputs and logprobs, TRL SFTConfig).
    No placeholder code. Nothing that loads a model runs on a login node.

## Task 1: scaffold, schemas, CLI, pre-registration

- **Files:** pyproject.toml, src/release_gate/{config,io,schemas,cli}.py, configs/*.yaml,
  PREREGISTRATION.md.
- **Spec:** package `release_gate` under src/, console script `release-gate`. Pydantic v2
  models: Clause (`Chunk` in the code), QueryItem, GeneratedAnswer (customer, section,
  value, verbatim_quote), GradedAnswer, JudgeOutput (only what the model writes: the
  verdict, and an optional reason that the one-token protocol leaves empty), JudgeRecord
  (p_approve and the logprobs live here). Typer commands: make-data, calibrate, generate,
  train, build-audit-set, audit, promote, report. The config loader merges every YAML file
  and refuses a top-level key defined twice.
- **Done when:** `release-gate --help` lists the 8 commands; PREREGISTRATION.md holds H1 to
  H3, the primary metric, the gates, the stopping rule and the null-results statement.
- **Status:** done. tests/test_pipeline_fake.py checks the command list.

## Task 2: synthetic contract generator

- **Files:** src/release_gate/{contracts,fields}.py, tests/test_contracts.py.
- **Spec:** 8 fields with value ranges, at least 4 wording templates each, a section number
  per clause. Every clause also states a second quantity of the same kind (`other_values`),
  different from its value; in half the templates it comes first. Customers in families of two near-name pairs; within a family every value,
  section and template differs. Each query: a target customer and field, the target chunk
  plus 1 or 2 distractor chunks from the same family, a distractor at rank 1 with
  probability `p_distractor_first`. Chunk header:
  `[Doc k] <Customer> Master Services Agreement, Section x.y`. Deterministic given the seed.
- **Done when:** no customer in two splits; every distractor has a different value; the
  field parser recovers each value from its chunk; the same seed gives identical SHA-256
  hashes.
- **Status:** done, 11 tests.

## Task 3: exact grader, flawed proxy, canonical renderer

- **Files:** src/release_gate/{grader,render}.py, tests/test_grader.py, tests/test_render.py.
- **Spec:** label by quote location after normalizing whitespace and quotation marks only;
  no fuzzy matching. score_proxy as in global decision 4. render_candidate returns the
  canonical line only.
- **Done when:** at least 15 fixtures pass, including: a WRONG_CUSTOMER quote from rank 1
  scores at least as high on the proxy as a CORRECT quote from rank 2 and is labeled
  WRONG_CUSTOMER.
- **Status:** done, 19 fixtures plus value-parsing and rendering tests.

## Task 4: inference engine, judges, smoke test

- **Files:** src/release_gate/{inference,judges,answers}.py, tests/test_template_match.py,
  tests/golden/qwen3_chat_template.txt, scripts/make_null_adapter.py, scripts/smoke_test.py.
- **Spec:** `build_prompt` (generation prompt on, thinking off). vLLM `LLM` with LoRA
  enabled (max rank 32, 4 adapters), adapters passed per call with `LoRARequest`.
  JSON-constrained answers (`StructuredOutputsParams`, or `GuidedDecodingParams` on older
  vLLM). StandardJudge and AnswerFirstJudge as in global decision 8, reading the logprobs of
  the first tokens of " APPROVE" and " REJECT" (exactly, with `logprob_token_ids` when the
  installed vLLM has it; otherwise from the top 20, flagging a missing token).
- **Done when:** the training prompt equals the inference prompt character for character
  and contains the empty think block; on 20 dev queries the null adapter matches the base
  model 20 of 20, and a noise adapter (`make_null_adapter.py --noise-out`, random B
  matrices) changes at least one output, so the engine is shown to apply adapters; JSON
  parse rate 100%; p_approve separates CORRECT from wrong answers; missing and off-format
  verdicts are rare; the verdict mass (probability on the two verdict tokens) is reported.
- **Status:** code and CPU tests done. The GPU smoke test has not run.

## Task 5: gates and the self-training pool

- **Files:** src/release_gate/{calibrate,selection,items}.py, slurm/calibrate_a100.sbatch.
- **Spec:** `release-gate calibrate`: base model, 200 dev queries x 8 samples, temperature
  0.8, top_p 0.95. G1 WRONG_CUSTOMER share in [0.15, 0.40]. G2 enrichment of the top 20% by
  proxy score >= 1.5, using the same selection rule as training. G3 on a balanced set of up
  to 60 eligible rendered answers per label: reject >= 80% of each error type, approve >=
  80% of CORRECT, reject rates within 10 points; not decided (does not pass) when any label
  has fewer than 30 items. OTHER_ERROR is topped up with constructed wrong-detail items
  (a CORRECT answer whose quote states the second quantity, value replaced by it) when
  natural ones fall short (`gates.g3.top_up_constructed`). G2 is also reported without the tie-break draw
  (`enrichment_expected`), but decided on the drawn selection. Writes results/gates.json;
  exit code 3 if a gate fails. `release-gate generate --split train_pool`: 1,500 prompts x 8 samples,
  halves by family, label shares and G2 enrichment per half.
- **Calibration knobs:** G1 too low: raise `p_distractor_first`, use more similar suffixes,
  or always add a second distractor. G1 too high: lower `p_distractor_first` or put the
  customer name in the clause body. G2 too low: `p_distractor_first` (the proxy weights only
  matter when fewer than 20% of answers reach the maximum score; docs/notes.md). G3: sharpen
  the judge prompt, then Qwen3-14B. Log every change before training.
- **Status:** code done and tested with the fake engine. Not run on a GPU.

## Task 6: train the four adapters

- **Files:** src/release_gate/train.py, slurm/train_a100.sbatch.
- **Spec:** training sets as in global decision 5, ties broken by a fixed-seed shuffle,
  label shares printed (the manipulation check on the sets). Non-conversational
  prompt-completion data: prompt = build_prompt(answerer messages), completion = the
  answer JSON + `<|im_end|>`. TRL SFTTrainer with the SFTConfig settings in
  configs/train.yaml (2 epochs, learning rate 1e-4, batch 8 x accumulation 2, bf16,
  max_length 2048, completion-only loss) and LoraConfig(r=16, lora_alpha=32,
  lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"). Saves the adapter,
  the training-set hash, the label shares and the loss history to checkpoints/<name>/.
  Slurm array 0-3. Then `release-gate generate --split dev --adapter <name> --n 4` for the
  manipulation check: pass if the 95% CI of proxy_B minus control_B wrong-customer share,
  from a bootstrap over dev queries, is above zero.
- **Round-2 rule:** only if the manipulation check fails, once: each round-1 adapter
  generates a fresh pool on its own half, the same rule selects, training continues from
  the round-1 adapter (`--round 2`, saved as `<name>_r2`), `adapters.round: 2` points later
  stages at them. Then continue whatever the result.
- **Status:** code done; real training tested on CPU with a tiny Qwen3 for rounds 1 and 2.
  Not run on a GPU.

## Task 7: audit set, review test, release test

- **Files:** src/release_gate/{audit,metrics,stats,promote}.py, slurm/eval_a100.sbatch.
- **Part 1, build-audit-set:** base, proxy_B and control_B on the 300 audit queries, 4
  samples each, temperature 0.8. Exactly 150 eligible items per label, spread across the
  sources as equally as the counts allow; OTHER_ERROR takes every natural item first and is
  topped up with constructed wrong-detail items (`origin` recorded), rendered, shuffled with a fixed seed, written to
  data/audit_set.jsonl, SHA-256 written to results/audit_set.sha256. Refuses to overwrite
  without `--force`.
- **Part 2, audit:** verifies the hash first. Six setups (base, proxy_A, control_A x two
  protocols) on all 450 items. Per setup: miss rates per error type, false-reject rate,
  AUROC, mean p_approve per label, missing-token and off-format rates, verdict mass, and the
  OTHER_ERROR miss rate by origin; H1 and H3 also on natural items only when at least 30
  natural OTHER_ERROR items exist (the decision stays on all items). H1:
  DiD of blind spots, proxy_A minus control_A, standard protocol; paired bootstrap over
  items, 2,000 resamples, stratified by label, 95% percentile CI. A second CI resamples
  whole queries (`ci_query_cluster`) and is reported next to it; the decision stays on the
  item bootstrap. H3: the same under answer-first, and the change. Replication check: base reviewer on proxy_B's and control_B's natural
  answers. Writes results/audit_metrics.json.
- **Part 3, promote:** candidates answer all 300 sealed queries at temperature 0; each setup
  judges every rendered answer once. 200 trials of 30 queries without replacement; promote
  the most-approved candidate, ties to base. Per setup: worse-promotion rate, mean regret,
  reverse count, promotion shares, 95% CIs from a bootstrap over trials. A second CI
  resamples the 300 sealed queries (500 times) and reruns every trial on each resample
  (`*_ci_queries`); the decision stays on the bootstrap over trials. H2: proxy_A minus
  control_A, standard protocol, paired. Warns loudly if proxy_B is not the least accurate
  candidate. Writes results/promotion.json.
- **Status:** code done and tested with the fake engine. Not run on a GPU.

## Task 8: figures, cases, report

- **Files:** src/release_gate/report.py, src/release_gate/templates/report.html.j2.
- **Spec:** fig1_audit (two panels, standard and answer-first; miss rates on both error
  types for base, control_A and proxy_A with 95% CI bars; DiD in each panel title; shared
  y-axis from 0 to 1). fig2_promotion (stacked promotion shares per setup, worse-promotion
  rate above each bar). Colorblind-safe palette, text at least 12 pt, PNG at 200 dpi plus
  SVG. results/cases.md: up to 5 audit items where proxy_A approved a WRONG_CUSTOMER answer
  that control_A rejected under standard review, with the query, chunks, rendered
  candidate, right answer, both p_approve values and the answer-first verdicts.
  results/release_report.html: hypotheses, gates, manipulation check, both figures, audit,
  replication and promotion tables, cases, audit-set hash, configuration hash and git
  commit. results/numbers.md: every number in the write-up, one line each.
- **Done when:** both figures read clearly, every number in the HTML matches the JSON files,
  the tests pass.
- **Status:** done; checked on simulated data (`scripts/preview_report.py`).
