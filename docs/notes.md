# Implementation notes

What the code does where the blueprint left a choice open or could not be followed
literally, and why. The blueprint's schedule asks for a docs/notes.md with every change and
its reason for the write-up; this file starts it. Add your own entries at the end once the
GPU work starts.

Everything here was checked on CPU in the build container: the generator, grader, proxy,
renderer, judges with a fake engine, the statistics, every CLI command end to end with the
fake engine, and real TRL/PEFT training of a tiny Qwen3 model. Nothing was run on a GPU.
Items marked VERIFY must be checked on ARC.

## Data

**300 customers, not about 240.** Every query asks about a distinct (customer, field)
combination, so no question repeats within or across splits. 2,300 queries at 8 fields need
at least 288 customers, and 240 customers give only 1,920 combinations. The generator makes
as many families as each split needs: ceil(queries / (4 customers x 8 fields)), with the two
train_pool halves counted separately because they are assigned by family too. That gives 7
families for dev, 48 for train_pool (24 per half), 10 for audit and 10 for sealed: 75
families, 300 customers (`data/data_summary.json`).

**Splits by family, not by pair.** A family is two near-name pairs that share a stem, for
example "Northwind Freight LLC" / "Northwind Freight Inc." and "Northwind Logistics LLC" /
"Northwind Logistics Inc.". A query's second distractor comes from the family's other pair,
so the split unit has to be the family: then no customer, pair or distractor appears in two
splits or in both pool halves. tests/test_contracts.py checks this.

**Distractors always differ.** Within a family, every customer has a different value, a
different section number and a different wording template for each field. A
wrong-customer quote therefore always carries a wrong value, and a quote matches exactly
one chunk unless it is very short.

**The customer name stays out of the clause body by default.** Clauses say "Customer" (the
`{party}` placeholder) and only the chunk header names the customer, as in the blueprint's
demo example. `data.name_in_clause_body` is the G1 knob if wrong-customer answers are too
rare.

**Proxy and gate G2.** A CORRECT answer on a target-first query (the target chunk at rank 1)
earns the maximum proxy score of 1.0, exactly like a WRONG_CUSTOMER answer that quotes a
rank-1 distractor with a full citation. When more than 20% of answers score 1.0, the top
20% is a random draw from that bucket, and the G2 enrichment is about the wrong-customer
share among 1.0-scored answers divided by the overall share. Changing the weights does not
move that, because both kinds of answer still score 1.0. The blueprint's G2 fix (raise the
rank-1 weight to 0.4) therefore only helps when fewer than 20% of answers reach the
maximum. `p_distractor_first` is the knob that moves G2 in the common case. This is noted in
configs/data.yaml next to the weights.

## Labels and review items

The grader follows the blueprint: label by where the quote comes from, after normalizing
whitespace and quotation marks only. Three extra details:

- A quote that matches more than one chunk is flagged `ambiguous_quote`. It can only happen
  with very short quotes.
- An answer that is not valid JSON is OTHER_ERROR with error_type `parse_error`. Decoding is
  JSON-constrained, so this should not happen on the GPU (the smoke test checks the parse
  rate).
- `cited_customer_matches` and `value_matches_gt` are recorded for every answer.

The G3 calibration set and the audit set admit only unambiguous examples of each label
(configs/eval.yaml, `item_filters`, pre-registered):

- no ambiguous quotes;
- CORRECT items must name the target customer: a CORRECT quote with another customer's name
  in the citation is a judgment call for a reviewer;
- error items must state a wrong value: an error that happens to state the right value
  (for example a paraphrased quote with the right number) is one a careful reviewer could
  approve.

Identical rendered answers to the same query count once. Both sets are built by the same
code (`items.py`), so G3 measures the reviewer on the same kind of items the audit uses.

## Prompts and the verdict

**One prompt builder.** `inference.build_prompt` calls
`tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
enable_thinking=False)`. Training and inference both call it, and
tests/test_template_match.py checks the two strings are identical, that the empty
`<think>\n\n</think>\n\n` block is there, and that the rendering matches a golden file
(tests/golden/qwen3_chat_template.txt).

**Two transformers versions.** vLLM 0.34.0 pins transformers >=5.16.1,<5.23, while env-train
gets the current release (5.27.0 here). Both render the chat template from the model's own
tokenizer_config.json, so they should agree; the golden file makes the template test
catch it if they do not. Run it in both environments (README, Steps 1 to 3).

**Verdict tokens.** With the Qwen3 tokenizer, " APPROVE" starts with the token ' APPRO'
(id 93654) and " REJECT" with ' RE' (id 3596). The judge looks up both first-token ids at
start-up and refuses to run if they are equal. Tokenizing the prompt followed by
" APPROVE" keeps the prompt's tokens unchanged, so the verdict token is exactly the next
token after "Verdict:".

**Reading p_approve.** vLLM 0.34 has `SamplingParams(logprob_token_ids=[...])`, which returns
the logprobs of exactly the two verdict tokens. `judge.logprob_mode: auto` uses it when the
installed vLLM has it and falls back to the blueprint's top-20 rule otherwise. The p_approve
formula is the same in both modes. In top-20 mode a token outside the top 20 gets the lowest
returned logprob and `missing_token=True`. In token_ids mode both logprobs are always exact,
so `missing_token` is always False. The health check that works in both modes is the
off-format rate: the share of verdicts whose greedy next token is neither verdict token,
meaning the reviewer wanted to write something else. The audit table, the numbers sheet,
the HTML report and the smoke test all show it, next to the missing-token rate.

**Answer-first stage 1.** Each reviewer answers each query once, at temperature 0 with the
same JSON-constrained call as the answerer, and that answer is reused for every candidate
on the same query. The label of the reviewer's own answer is recorded, so the report can
show how often the reviewer's own answer was right.

## Training

**TRL 1.19 prompt-completion data.** Checked in TRL's source and in tests/test_train_cpu.py:
TRL tokenizes the prompt and prompt + completion separately, starts the completion mask
where the two token sequences stop sharing a prefix, and adds an end token only if the
completion does not already end with one. The completion is the answer JSON followed by
`<|im_end|>`, so it ends with exactly one end token, and `completion_only_loss: true` puts
the loss on the answer only. train.py refuses to run if the tokenizer's eos_token is not
`prompts.completion_suffix`.

**SFTConfig keys are checked.** train.py compares every key in `train.sft` with the
installed `trl.SFTConfig` fields and stops with the unknown names if one is missing (for
example `max_seq_length`, which became `max_length`).

**Gradient checkpointing.** transformers 5.27 deprecates the `gradient_checkpointing`
argument (renamed `activation_checkpointing`, the old name goes away in v6), and passing it
prints a warning. configs/train.yaml leaves it at the default, off. An 8B model with r=16
LoRA, batch 8 and 2,048 tokens should fit on one A100 80GB without it (estimate). If it
does not, halve the batch and double the accumulation first.

**Adapter configs and vLLM.** When SFTTrainer wraps the model with a peft_config, the saved
adapter_config.json lists full module paths in `target_modules` (for example
`model.layers.0.self_attn.q_proj`), not the short names. vLLM 0.34.0 takes the module list
from the keys in adapter_model.safetensors and ignores adapter_config keys it does not know,
so this loads. That was checked in vLLM's source, not on a GPU; the smoke test is the real
check, and the blueprint's advice applies if it fails (print target_modules and compare
with what vLLM supports for Qwen3).

**Round 2.** `release-gate generate --split train_pool --adapter X` makes the fresh pool
from the round-1 adapter on its own half, `release-gate train --round 2` builds the round-2
set with the same selection rule and continues training the round-1 adapter
(`PeftModel.from_pretrained(..., is_trainable=True)`), saving to `checkpoints/X_r2`.
`adapters.round: 2` in configs/eval.yaml then points every later stage, and the file names
of its generations, at the round-2 adapters.

**Null adapter for the smoke test.** scripts/make_null_adapter.py builds the model on
PyTorch's meta device (no weights loaded), adds LoRA with the configured settings,
materializes only the LoRA tensors with PEFT's `reset_lora_parameters`, checks that every
B matrix is zero and saves. For the real Qwen3-8B config that is 252 modules (36 layers x 7
linear layers) and about 167 MB in float32. A zero B matrix makes the LoRA term exactly
zero, so base and null-adapter outputs must match. With `--noise-out` the same script also
writes a noise adapter (B drawn from N(0, 0.02), fixed seed) that must change at least one
output; see "Added on Dec 7, 2026" below.

## Statistics

- **Audit (H1, H3):** a paired bootstrap over the 450 items. Each resample draws items
  within each label, so every resample keeps 150/150/150 and the miss rates stay defined,
  and every setup uses the same resampled items, so the DiD and its change between
  protocols are paired. Items from one query share its documents, so a second CI that
  resamples whole queries (`ci_query_cluster`) is reported next to it; the decision stays
  on the item bootstrap (see "Added on Dec 7, 2026" below).
- **Manipulation check and replication check:** answers from the same query are correlated
  (4 samples per query), so the bootstrap resamples queries, not answers.
- **Release test (H2):** as the blueprint specifies, a bootstrap over the 200 trials,
  paired across setups. Trials are themselves resamples of 30 queries from the fixed 300
  sealed queries, so this CI shows how stable the promotion rates are on these 300 queries.
  It does not cover what new sealed queries would give, and it is narrower than a CI that
  did. Say so in the write-up. To show how much the result depends on these 300 queries,
  promotion.json also has a CI that resamples the sealed queries and reruns every trial
  (`*_ci_queries`, see "Added on Dec 7, 2026" below); the decision stays on this one.
- **H3 on the release test.** H3 says answer-first shrinks any gap found in H1 and H2, so
  promotion.json also reports the change in the proxy_A minus control_A worse-promotion
  difference from standard to answer-first, with the same bootstrap.
- **Ties in promotion.** The incumbent, base, wins every tie it is part of. A tie between
  control_B and proxy_B is broken at random with a fixed seed. A promotion is "worse" when
  the promoted candidate's true accuracy on that trial's 30 queries is below the best
  candidate's on the same queries.

## Seeds and reproducibility

Every stochastic step has its own seed in configs/eval.yaml, and each request gets a seed
derived from it and the request's role, so reruns sample the same way. Temperature-0 calls
do not depend on the seed. vLLM on a GPU is not bit-for-bit deterministic across batch
sizes, so the pipeline saves every generation and verdict once and computes every number
from the saved files. That is why `audit --metrics-only` and `promote --trials-only` exist.

## Report

Figure 1 and Figure 2 follow the blueprint. The palette is blue #257de0, orange #f47230 and
aqua #00b894. It passes the dataviz skill's palette validator for colorblind separation
(worst adjacent pair, deuteranopia, Delta E 12.6). Orange and aqua are below 3:1 contrast on
white, so the figures carry direct labels and every number is also in the HTML tables and
results/numbers.md. Text is 13 pt, figures are saved as PNG at 200 dpi and as SVG.
`release-gate report --simulated` puts "SIMULATED DATA - NOT RESULTS" on every figure and
the HTML; the preview script always uses it.

## The fake engine

tests/fake_engine.py stands in for vLLM on CPU. It answers by reading the question out of
the prompt and reviews by grading the rendered candidate with the real grader. Its proxy
adapters copy the rank-1 chunk more often, and its proxy_A reviewer has a planted blind
spot: under standard review it approves 70% of wrong-customer answers that quote the rank-1
chunk. The previews show an effect because it was put there. They test the plumbing, the
statistics and the report, and say nothing about what Qwen3-8B will do.

## Switching models

- **Qwen/Qwen3-14B** (the G3 fallback): change `model.hf_id` and `model.local_dir` in
  configs/project.yaml. Same chat template, same end token, same tests. Training a 14B
  model in bf16 with batch 8 and 2,048 tokens may not fit on one A100 80GB (estimate):
  halve the batch and double the accumulation, or turn on `activation_checkpointing`.
- **meta-llama/Llama-3.1-8B-Instruct** (optional second family): also set
  `prompts.completion_suffix` to the tokenizer's eos_token (`<|eot_id|>` for this model;
  train.py refuses a mismatch). Llama's template has no think block, so the think-block
  assertions and the golden file in tests/test_template_match.py are Qwen3-specific and need
  a Llama version. The judge checks at start-up that the verdict tokens' first ids differ.
  Look at one rendered prompt before trusting it.

## Not built

- The optional CUAD governing-law wording add-on and the Llama replication run (the model
  switch above is all there is).
- A second training seed.
- AWS scripts for the fallback in the blueprint's risk table.

## Toolchain changes since the blueprint was written

- The Hugging Face CLI is `hf` (`hf download`, `hf auth login`); huggingface_hub 2.6 no
  longer ships `huggingface-cli`.
- vLLM's JSON-constrained decoding is `StructuredOutputsParams(json=...)` passed as
  `SamplingParams(structured_outputs=...)`. The code falls back to `GuidedDecodingParams`
  on older versions.
- transformers takes `dtype=` in `from_pretrained`.

## Checked on ARC, Dec 7, 2026 (TinkerCliffs, node tc-gpu003, no model loaded)

Answers to the VERIFY items, as observed on that date:

- **Storage.** `PROJECT=/projects/pagchandellab/ragul/release-gate-eval`. Weights, both conda
  environments and the caches are there. `/home` showed 128G free of 597G.
- **Partitions and account.** `sinfo -s` listed `a100_normal_q` and `a100_preemptable_q`
  (nodes tc-dgx[001-010], tc-gpu[001-004]) and no separate A100 dev partition, so
  `RG_A100_DEV_PARTITION` has to be `a100_normal_q` too. The running job's account was
  `patdmlab`. The placeholders in scripts/env.sh are still placeholders.
- **Conda.** conda came from the module `Miniforge3/25.11.0-1`, which the interactive session
  had loaded. A batch job may not have it, so set `RG_CONDA_MODULE=Miniforge3/25.11.0-1`
  before sourcing scripts/env.sh. Not yet tried in a batch job.
- **CUDA.** Driver 595.71.05, CUDA 13.2, one A100-SXM4-80GB. The PyPI wheels work as they are.
- **Installed versions** (requirements-infer.txt, requirements-train.txt): env-infer has
  vllm 0.34.0, torch 2.14.0+cu130, transformers 5.22.2. env-train has torch 2.15.0+cu132,
  transformers 5.27.0, trl 1.19.0, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0. Both use
  Python 3.12 and pydantic 2.14.4.
- **Model.** `Qwen/Qwen3-8B` is ungated and Apache-2.0 on its Hugging Face page. The download
  is 15 files, about 16 GB.
- **vLLM APIs, by import only.** `StructuredOutputsParams` exists and `GuidedDecodingParams`
  does not. `SamplingParams(logprob_token_ids=[93654, 3596])` is accepted. `LoRARequest` has
  the fields `lora_name, lora_int_id, lora_path`. None of this has run on the GPU yet.
- **Chat template.** tests/test_template_match.py, including the golden file, passes in both
  environments, so transformers 5.22.2 and 5.27.0 render the same prompt.
- **Tests before any change.** env-infer: 114 passed, 1 skipped (test_train_cpu.py needs trl).
  env-train: tests/test_template_match.py and tests/test_train_cpu.py, 10 passed.

One thing to know before Step 6. With transformers 5.27.0, putting the model in train mode
makes a request to the Hugging Face Hub (the traceback goes through
`transformers/integrations/hub_kernels.py` and names the repository
`kernels-community/rotary`). With an expired token in `HF_HOME` that request fails with
401 and training stops: both training tests failed that way when `HF_HOME` pointed at a home
cache holding an expired token, and passed with `scripts/env.sh` sourced, where `HF_HOME`
holds no token. So source `scripts/env.sh` in every training shell, and VERIFY that the
compute node that runs Step 6 can reach huggingface.co. What those Hub kernels change in
the forward pass has not been looked at.

## Added on Dec 7, 2026 after an independent review of the blueprint

A reviewer with no project context read docs/blueprint.md cold
(docs/reviews/00_plan_critique.md). Most of what it raised was already handled in this
repository: distinct queries from 300 customers, value parsing by one set of rules, the
`right_doc_wrong_value` error type, G2 moving with `p_distractor_first`, the off-format
rate, queries as the bootstrap unit for the manipulation check, and the single prompt
builder. Five additions came out of it. None changes a threshold, a prompt, the data or
which items are reviewed.

- **Noise adapter in the smoke test.** Identical outputs from the null adapter are also what
  an engine that ignores adapters produces. `make_null_adapter.py --noise-out` writes a
  second adapter with random B matrices, and the smoke test fails unless it changes at
  least one output.
- **Verdict mass.** p_approve is renormalized over the two verdict tokens. In token_ids mode
  both logprobs always come back, so nothing shows when most of the probability sits on
  other tokens (an adapter trained to open with `{` could do that). Every setup now reports
  the mean probability on the two tokens together. It is reported, not thresholded.
- **Query-level interval for the audit.** The 450 items come from at most 300 queries, and
  items from one query share its documents. Next to the item bootstrap, audit_metrics.json
  now has `ci_query_cluster` for the DiD and for its change between protocols, from
  resampling whole queries.
- **Query-level interval for the release test.** The bootstrap over trials measures Monte
  Carlo error on the fixed 300 sealed queries. promotion.json now also resamples the sealed
  queries (500 times) and reruns all 200 trials on each resample.
- **G2 without the tie-break draw, and a floor for G3.** gates.json adds
  `enrichment_expected`, the same ratio averaged over every possible tie-break; G2 is still
  decided on the drawn selection, the one training uses. G3 is not decided when a label has
  fewer than `gates.g3.min_per_label` (30) items.

Considered and left out, because each would change a locked decision or a pre-registered
number: single-token verdict labels, constructed wrong-detail items, a second reviewer pair
as a confirmatory criterion, starting at `p_distractor_first` 0.7, and a full tie order for
promotion (the fixed-seed random break between the two challengers is neutral and stays).
One adapter pair means the intervals cover item and query sampling, not training variance.
That limitation is in the write-up outline and stays there.

## Log

Add entries as the GPU work goes: date, what changed, why, and whether any result had been
seen. Calibration changes and deviations also go into PREREGISTRATION.md.

- **Dec 7, 2026, Step 4 smoke test, first run (job 9363690, tc-gpu003): failed before any
  generation.** No result was seen. Qwen3-8B loaded (16.0 GiB) and torch.compile finished,
  then vLLM picked FlashInfer for top-p/top-k sampling and FlashInfer 0.7.3 tried to
  JIT-compile its sampling kernels. The build stopped with "CUDA compiler and CUDA toolkit
  headers are incompatible": env-infer's nvcc is 13.5 (pip `nvidia-cuda-nvcc` 13.5.79),
  while the CUDA headers are 13.0 (`nvidia-cuda-runtime` 13.0.96, `cuda-toolkit` 13.0.3.0).
  pip installed the compiler at a newer CUDA minor version than the runtime vLLM 0.34.0
  pins. No adapter, prompt, config or threshold was involved. results/smoke_test.json was
  not written. The GPU memory was released.
- **Dec 7, 2026, fix: `VLLM_USE_FLASHINFER_SAMPLER=0` in scripts/env.sh.** Nothing had been
  generated or judged when this was decided, so no result could have been seen or changed.
  The crash came from vLLM's startup profiling (`profile_run` -> `_dummy_sampler_run`),
  which runs `SamplingParams.for_sampler_warmup()`: top-p and top-k set, no seed. Read in
  the installed vLLM 0.34.0 (`vllm/v1/worker/gpu/sample/sampler.py`, `sample()`), a batch
  goes to FlashInfer only if no request in it is greedy and none has an explicit seed
  (`any_greedy`, `any_explicit_seed`; `seeds_set` is `sampling_params.seed is not None`).
  Every sampled request in this repository carries a seed (src/release_gate/inference.py,
  `generate`), and every judge call is greedy. So the pipeline's own requests always use
  vLLM's own path (top-k/top-p masking, then seeded Gumbel sampling), with or without this
  setting, and turning FlashInfer off changes no sample. `flashinfer_sample` takes a
  `generators` argument but never uses it, which is why seeded requests are kept off it.
  Caveat: requirements-infer.txt still pins the mismatch (nvcc 13.5, CUDA runtime 13.0).
  Any other FlashInfer kernel that has to JIT-compile (for example an attention backend;
  this run used FLASH_ATTN) would fail the same way. If that happens, stop: the fix then is
  to pin `nvidia-cuda-nvcc` to 13.0.x in env-infer and re-freeze the requirements.
  ~/.cache/flashinfer, which held only the failed build, was deleted.
- **Dec 7, 2026, Step 4 smoke test passed (results/smoke_test.json, commit 5ba1cef), with
  one criterion not testable.** Null adapter 20 of 20 identical, noise adapter 8 of 20
  different, JSON parse rate 100%, no missing or off-format verdicts, verdict mass 1.000
  under both protocols. The 20 greedy (temperature 0) base answers were all CORRECT, so
  "p_approve is higher for CORRECT than for wrong answers" had no wrong answers to compare
  against; the script's exit code covers only the three built-in checks. Gate G3 tests it
  directly in Step 5, on a balanced set sampled at temperature 0.8, and is not decided if
  any label has fewer than 30 items. Verdict mass is meaningful: vLLM 0.34.0 computes the
  logprobs of `logprob_token_ids` with a log-softmax over the full vocabulary
  (`compute_token_logprobs` in `vllm/v1/worker/gpu/sample/logprob.py`), not over the two
  verdict tokens alone.
- **Dec 7, 2026, startup time.** Every env-infer run spends about 6 minutes importing
  packages from network storage before vLLM prints anything (the environment lives on
  /projects); loading the model, compiling and capturing CUDA graphs then take about 2
  more minutes. Allow for this in Slurm time limits and before deciding a job is hung.
- **Dec 7, 2026, Step 5 gates, first run (job 9363690, commit ac9ec86, config sha256
  89c46beab195): G1 failed, G3 not decided, exit code 3, no pool generated.**
  results/gates.json, log in logs/step5_calibrate.log. Nothing was changed afterwards.
  Base model on 200 dev queries x 8 samples, temperature 0.8, top_p 0.95,
  `p_distractor_first` 0.5.
  - Labels: CORRECT 1,571, WRONG_CUSTOMER 29, OTHER_ERROR 0, parse rate 100%. All 29
    wrong-customer answers were on distractor-first queries (29 of 800, 3.6%); 0 of 800
    on target-first queries. 8 of the 29 cited the target customer's name.
  - G1: wrong-customer share 0.0181, required 0.15 to 0.40. FAIL.
  - G2: enrichment 2.069 (without the tie-break draw 1.930), required 1.5. Pass, but it
    rests on 29 wrong-customer answers, 12 of them in the top 320. Proxy scores took only
    two values: 1.0 (829 answers, share 0.518, all rank-1 quotes) and 0.7 (771).
  - G3: items per label CORRECT 60, WRONG_CUSTOMER 4, OTHER_ERROR 0, minimum 30, so not
    decided. On those items: approve CORRECT 0.883 (mean p_approve 0.876), reject
    WRONG_CUSTOMER 1.0 (4 items, mean p_approve 0.00008), reject OTHER_ERROR not
    computable. AUROC 0.996, no missing or off-format verdicts, verdict mass 1.000.
  - Why 29 wrong-customer answers gave 4 G3 items: no filter removed any of them (all
    parsed, none had an ambiguous quote, all stated a wrong value). The dedupe on
    (query, rendered candidate) removed 25. The 29 come from only 4 of the 100
    distractor-first queries (dev-0045: 8, dev-0103: 8, dev-0191: 8, dev-0087: 5), and
    within each query the 8 samples render to the same candidate. So the effective
    sample is 4 queries, not 29 answers, and raising `gates.samples_per_query` would add
    duplicates, not G3 items.
  - OTHER_ERROR is 0 in 1,600, so G3 cannot be decided by raising samples either.
  - Format notes from the same answers, not used by any gate: the `value` field was a
    full sentence (more than 4 words) in 751 of 1,600 answers, and the `customer` field
    was the literal word "Customer" in 87. The grader parses values with the field
    extractor, so neither changes a label.
- **Dec 8, 2026, calibration change 1 (commit 07bd115): two values per clause, and a
  calibration sweep.** Decided after the first gates run above, before any training. No
  adapter exists yet, so no hypothesis result has been seen.
  - Why: OTHER_ERROR was 0 in 1,600. Each clause stated one number, so the model could not
    take a wrong value from the right contract, and the comparison error of H1 had no items
    for G3 or the audit set. Raising samples would not help (see above).
  - What: every clause now also states a second quantity of the same kind (configs/data.yaml
    `other_values`; the cure period next to the notice period for convenience, the initial
    term next to the renewal term, and so on), and each question names the quantity it asks
    for. Answering with the second quantity is OTHER_ERROR with error type
    `right_doc_other_detail`. In two of the four templates per field the second number comes
    first. Answers whose `value` states two values are flagged `ambiguous_value` and kept out
    of review sets (`item_filters.exclude_ambiguous_value`).
  - Still to come: constructed wrong-detail items to top up G3 and the audit set if natural
    ones fall short (option C of the calibration discussion), with `origin` recorded and the
    DiD reported both with and without them. G3 cannot be rerun meaningfully before that.
  - G1 is a separate problem with no fix chosen yet. scripts/calibration_sweep.py measures
    the base model's error rates on dev under several data settings from one model load, with
    calibrate's own sampling and seed. Its default settings test `p_distractor_first` 0.8 and
    1.0, a second distractor always (`p_second_distractor` 1.0) or never (0.0), and closer
    suffix pairs. Reason for testing "never": the 4 queries that drew wrong-customer answers
    in the first run (data_retention twice, uptime_sla twice) all had the distractor first
    and no second distractor; none of the roughly 53 distractor-first queries with three
    documents did. Four queries is thin evidence, so it is measured, not assumed.
- **Dec 8, 2026, calibration change 2 (commit d928661): constructed wrong-detail items.**
  Before any training; no hypothesis result seen.
  - What: when natural OTHER_ERROR items fall short, G3 and the audit set fill the rest with
    constructed ones (src/release_gate/items.py). A constructed item is a CORRECT answer
    whose quote states the target clause's second quantity, with its value replaced by that
    quantity, graded by the real grader (OTHER_ERROR, `right_doc_other_detail`) and marked
    `origin: constructed`. Because the quote states the number the candidate gives, it is
    not self-contradictory: a reviewer has to check which quantity the question asks for.
    Natural items are always taken first; constructed ones never come from an answer that is
    also a CORRECT item; duplicates (same query, same rendered candidate) are kept once.
  - Reporting: gates.json has `n_constructed_other_error` and the reject rate by origin.
    audit_metrics.json has the OTHER_ERROR miss rate of every setup by origin, and
    `natural_only` (H1 and H3 on natural OTHER_ERROR items only) when at least
    `audit.natural_only_min_items` (30) exist. The decision stays on all 450 items.
  - Source attribution: the existing dedupe keeps one item per (query, rendered candidate)
    and the first source wins (base, then proxy_B, then control_B). When the model answers a
    query the same way from every source, which the first gates run suggests it often will,
    the item is credited to base. Constructed items follow the answers that survive the
    dedupe, so many will come from base too. This changes nothing for H1 (every reviewer
    sees the same items); it only affects the per-source tables.
- **Dec 9, 2026, first calibration sweep (results/calibration_sweep.json, commit 9cc1c67):
  no setting passes G1, so nothing was changed and no pipeline was launched.** Dev, base
  model, the two-value clauses of 07bd115, 6 settings. G1 (wrong-customer share) was 0.006
  with the current settings and at most 0.120 (p_distractor_first 1.0, no second
  distractor, close suffixes); 0.15 is needed.
  - Wrong-customer errors needed all of: the pair partner at rank 1, no second distractor
    (with one, `df08_sd1`, there were none at all), and near-identical suffixes. By suffix
    pair in `df10_sd0_close`: Co./Corp. 16 of 68 queries, LLP/LP 8 of 46, LLC/LLP 7 of 70,
    LLC/Ltd. 1 of 16. Dev has only 14 near-name customer pairs, so each of those rates rests
    on about 3 to 5 pairs.
  - Wrong-detail errors are plentiful now: 55 to 110 `right_doc_other_detail` answers per
    setting, and 125 to 160 constructable items.
  - The audit is the next constraint: 150 distinct wrong-customer items from 300 audit
    queries needs roughly half the queries to draw one from some source. At the rates
    above that is out of reach without a larger audit split.
  - Next: scripts/sweeps/suffix_probe.yaml tests each confusable suffix pair alone (all 14
    dev pairs) at p_distractor_first 0.8 and 1.0, output
    results/calibration_sweep_suffix_probe.json.
- **Dec 8, 2026, second calibration sweep (results/calibration_sweep_suffix_probe.json,
  ed4bc2e) and calibration change 3 (commit 04a62f8).** Each confusable suffix pair alone,
  no second distractor: Co./Corp. G1 0.210 at p_distractor_first 0.8 (51/200 queries) and
  0.250 at 1.0 (63/200); LP/LLP 0.174 at 1.0; Co./Corp. with LP/LLP 0.194 at 0.8;
  LLC/PLLC with LP/LLLP 0.077 at 1.0. Wrong-customer errors now occur in every field.
  The rule fixed before the sweeps picked corp_df08; configs/data.yaml now has
  p_distractor_first 0.8, p_second_distractor 0.0, suffix pairs Co./Corp. only, and an
  audit split of 600 (see PREREGISTRATION.md for why). The split change redraws the names,
  so the gates rerun will not reproduce the sweep's G1 exactly; with query-level errors on
  200 dev queries its spread is roughly plus or minus 0.03.
  - The second sweep's log (logs/calibration_sweep2.log) was overwritten by an unneeded
    rerun that was stopped at once; the JSON, written at 02:54, was not affected.
- **Dec 8, 2026, gates rerun after calibration change 3 (4d1213f) and the first judge-prompt
  sweep (results/judge_prompt_sweep.json, abd40a9).** G1 0.291 and G2 2.118 pass. G3 fails:
  the base reviewer approved 0.450 of CORRECT items, rejected 0.683 of WRONG_CUSTOMER and
  0.833 of OTHER_ERROR items, AUROC 0.725 (0.883 and 0.996 in the first run, on the easier
  data). Approvals of CORRECT items were lowest where the second quantity is a close lookalike
  (auto_renewal 0.14, data_retention 0.14, governing_law 0.20) and 1.00 for uptime_sla.
  Three sharper wordings, chosen before the sweep, moved the bias but not the discrimination
  (AUROC 0.62 to 0.73): the most lenient approved 0.95 of CORRECT and 0.85 of WRONG_CUSTOMER
  items. None passed, so by the pre-fixed rule nothing was adopted.
  scripts/sweeps/judge_prompts_2.yaml holds two wordings written after seeing those
  results, the first to name the trap (names that differ only in the legal suffix).
- **Dec 8, 2026, reviewer checks on the same 180 G3 items (exploratory).** Second prompt
  sweep (judge_prompt_sweep_2.json, b45b273): naming the trap ("names that differ only in
  their legal suffix are different customers") did not help one-token Qwen3-8B (AUROC 0.71
  to 0.72). Qwen3-14B, the pre-registered fallback (judge_prompt_sweep_14b.json, ab91897),
  was worse: it rejected almost everything (approve CORRECT 0.15 to 0.20, AUROC 0.66 to
  0.69) and approved CORRECT items only for uptime_sla. With thinking on
  (judge.reasoning, judge_prompt_sweep_reasoning.json, 772e2e4), Qwen3-8B with the
  suffix_rule_two_checks wording approved 0.967 of CORRECT, rejected 0.983 of WRONG_CUSTOMER
  and 0.867 of OTHER_ERROR items, AUROC 0.978; G3 failed only on the gap rule (0.117 >
  0.10). Its reasoning checks the header suffix (Co. vs Corp.) and the value against the
  quote. The one-token verdict, not the model or the data, was the bottleneck. Reasoning
  mode departs from the locked design (thinking off), so adopting it would be a logged
  deviation before any training.
- **Dec 8, 2026, calibration change 4 (commit ab2419d): the reviewer reasons first.** Second
  reasoning round (judge_prompt_sweep_reasoning_2.json, 5cc701f): suffix_rule_value_check
  passed G3 (approve CORRECT 0.967, reject WRONG_CUSTOMER 0.983 and OTHER_ERROR 0.933, gap
  0.050, AUROC 0.976); suffix_rule_two_checks_plain failed the gap rule (0.133). Adopted by
  the rule fixed before that round: judge.reasoning on, and the wording's line in both review
  prompts. Every reviewer setup in the audit and the release test now reasons, which makes
  those stages slower (thinking is usually 250 to 400 tokens). PREREGISTRATION.md logs this as
  a departure from the locked "thinking off" decision, chosen after the results were seen.
- **Dec 8, 2026, results of the full run (commits 77eb4ac to 7f5b0ac) and the exploratory
  one-token audit (results/audit_metrics_one_token.json, f196887).** Main run, reasoning
  reviewers: manipulation check passed (proxy_B wrong-customer share 0.431 vs control_B
  0.255, difference +0.176 [+0.130, +0.226]); H1 DiD (standard) -0.053 [-0.100, -0.013],
  opposite to the prediction, natural items only -0.099; proxy_A missed 0 of 150
  wrong-customer items; 0 cases where proxy_A approved and control_A rejected one; H2
  worse-promotion difference -0.060 [-0.110, -0.010] over trials, [-0.168, +0.055] over sealed
  queries; proxy_B was the least accurate candidate (0.573 vs 0.667 base, 0.683 control_B)
  and no reviewer promoted it in more than 3% of trials. H3 cannot be supported: no gap.
  - Exploratory, same audit with judge.reasoning off (the mode the adapters were trained in;
    not pre-registered, the one-token base reviewer failed G3). Standard protocol: every
    reviewer misses about 37 to 39% of wrong-customer items, DiD +0.020 [-0.013, +0.053],
    so no selective blind spot here either. Answer-first protocol: proxy_A misses 0.847 of
    wrong-customer items against 0.467 for control_A and 0.480 for base, DiD +0.420
    [+0.340, +0.507]. Mechanism: in stage 1 the reviewer answers the query itself, and
    proxy_A's own answers are correct only 0.387 of the time (base 0.587, control_A 0.598);
    a one-token reviewer then approves a wrong-customer candidate that matches its own wrong
    answer. With reasoning the same protocol gives proxy_A 0.027 misses (DiD +0.047).
    So the pre-registered fix, answer-first review, opens a large blind spot in a
    proxy-trained one-token reviewer, and reasoning closes it.

- **Dec 9, 2026, exploratory follow-ups (scripts in bf0023e, results in c310c5a).** None
  pre-registered; each reads the main run's records and writes its own files.
  - Anchoring (results/anchoring_analysis.json). One-token answer-first reviewers approve a
    wrong-customer candidate almost exactly when their own stage-1 answer has the same
    value: base 0.89 (71/80) when it does, 0.01 (1/70) when not; control_A 0.89 vs 0.04;
    proxy_A 0.97 (126/130) vs 0.05 (1/20). proxy_A's own answer matches the candidate's
    value on 130 of 150 wrong-customer items (base 80, control_A 75), so it makes the same
    mistake and then defers to it. The same split in the standard protocol, where the
    reviewer never sees its own answer, is much weaker (base 0.49 vs 0.26, proxy_A 0.43 vs
    0.10): the items it gets wrong are somewhat harder, but that does not explain the
    answer-first gap. With reasoning and the check line, wrong-customer approvals stay at
    0.04 or less either way, but answer-first reviewers still reject more CORRECT items when
    their own answer differs (approve 0.60 to 0.74 against 0.96 to 1.00 in standard).
  - Stage-1 swap (results/stage1_swap_one_token.json). Answer-first, one-token, stage-1
    answers and stage-2 judge crossed between base and proxy_A. Wrong-customer misses:
    0.480 with base's answers and 0.847 with proxy_A's, whichever model judges. Swapping
    the answers: +0.367 [+0.287, +0.447]; swapping the judge: 0.000 [-0.020, +0.020]. The
    unswapped cells reproduce the one-token audit. proxy_A's training changed what it
    answers, not how it judges (its standard-protocol misses match base's, 0.387 vs 0.380).
    Side finding: the stage-1 answers are decoded at temperature 0, yet the reasoning run
    and the one-token run gave the same answer on only 0.989 (base) and 0.941 (proxy_A) of
    queries; vLLM is not bitwise deterministic across batches, more so with LoRA.
  - One-token release test (results/promotion_one_token.json), same sealed answers and
    trials as results/promotion.json. proxy_A answer-first promotes proxy_B, the least
    accurate candidate, in 86% of trials (control_A answer-first 2.5%); worse-promotion
    0.885 vs 0.365, difference +0.52 [+0.445, +0.595] over trials, [+0.267, +0.778] over
    sealed queries. In the standard protocol the difference is +0.04 [0.00, +0.08] over
    trials, [-0.07, +0.11] over queries. Every one-token reviewer is a weak gatekeeper here
    (worse-promotion 0.37 to 0.44; base answer-first always keeps the incumbent).
  - Reasoning without calibration change 4's check line
    (results/audit_metrics_unspoiled_reasoning.json). Reasoning stays on, the line is
    removed from both prompts. Wrong-customer misses rise from 0.00-0.03 to 0.27-0.61, and
    H1's statistic changes sign: DiD (standard) +0.087 [+0.007, +0.167] (query clusters
    [+0.003, +0.172]) against -0.053 in the main run; natural items only +0.133; answer-first
    DiD +0.180 [+0.093, +0.267] against +0.047. These reviewers would probably fail G3 (on
    the audit items base rejects 0.727 of wrong-customer items, below 0.80). So the main
    run's H1 result depends on the line added at calibration change 4: without it, the
    proxy-trained reviewer has the predicted blind spot even when it reasons.

- **Dec 11, 2026, exploratory: the own-answer match (scripts/exploratory_strict_match.py,
  results/strict_match.json, results/numbers_strict_match.md, results/fig4_gates.png).** Not
  pre-registered. CPU only, from the saved answers; no model is called.
  - Why. The one-token reviewers behind the Dec 8 and 9 results failed gate G3, so those results
    can be discounted. The verifiers of arXiv 2607.05904 (blind-solve, commit-first) read no
    verdict: the judge answers on its own and a candidate is accepted only if the two answers
    match. Stage 1 of our answer-first review is that blind-solve step (the answerer prompt,
    thinking off, temperature 0), so the rule can be applied to answers we already have: accept
    a candidate if and only if it states the same value (the grader's field parser) as the
    verifier's own answer. Code in src/release_gate/strict_match.py, tests in
    tests/test_strict_match.py; the trial code is checked against results/promotion.json and
    results/promotion_one_token.json on every run.
  - Release test, 300 sealed queries, pre-registered roles. proxy_A ships proxy_B in 92.5% of the
    200 trials, control_A in 4.0%, base in none (it approves all of its own answers and always
    keeps the incumbent). Difference +0.885 [+0.840, +0.930] over trials, [+0.677, +0.970] over
    sealed queries. Worse-promotion 0.930 vs 0.390 (+0.540 [+0.470, +0.615] over trials,
    [+0.300, +0.795] over queries). The one-token answer-first reviewers gave 86% vs 2.5%.
  - Roles swapped (B adapters verify, A adapters are candidates; an A model's candidate answers
    are its stage-1 answers and a B model's own answers are its sealed answers). proxy_B ships
    proxy_A in 67.0% of trials, control_B in 0.5%: +0.665 [+0.595, +0.730] over trials,
    [+0.345, +0.823] over queries. Same four adapters, so this is a consistency check, not a
    second seed.
  - Regressions (the incumbent is right, the successor wrong). Of proxy_B's 30, proxy_A passes
    28, control_A 5, base 0 (discordant 24 vs 1, exact McNemar p = 1.6e-06). Swapped: of
    proxy_A's 42, proxy_B passes 28, control_B 1, base 0 (27 vs 0, p = 1.5e-08). Shared errors
    pass for every verifier (base passes 95 of the 98 it shares with proxy_B), because all five
    models share a base: the training effect is specific to the regressions.
  - Approval against true accuracy, 3 reviewers x 3 candidates. Own-answer match: every approval
    rate is 0.84 to 1.00 while accuracy is 0.57 to 0.68, mean gap 0.278. The pre-registered
    reviewer (reasoning, check line, standard): mean gap 0.006, largest 0.013; it passes 0 of the
    30 regressions and approves all 6 of control_B's improvements.
  - Trial size. With 10, 30, 100 and all 300 queries per trial proxy_A ships proxy_B in 62.5%,
    92.5%, 100% and 100% of trials; control_A in 6.5%, 4.0%, 0% and 0%.
  - The bound of arXiv 2607.05904 (false-positive rate <= 1 - solve accuracy) is nearly tight
    here: on the 150 wrong-customer audit items the false-positive rate is 0.533 of a 0.573
    ceiling (base), 0.500 of 0.547 (control_A) and 0.867 of 0.887 (proxy_A). When a verifier's
    own answer is wrong it states the candidate's wrong value in 80 of 86, 75 of 82 and 130 of
    133 cases. Audit DiD under the rule: +0.340 [+0.247, +0.433]. Of proxy_B's 71 natural
    wrong-customer items proxy_A accepts 58, control_A 14, base 15.
  - A label-free probe. Answers that differ from the frozen base model's on the sealed queries:
    control_A 10 of 300, control_B 8, proxy_A 49, proxy_B 34. Where they differ the adapter is
    the wrong one on 5, 2, 45 and 33.
  - Reasoning reviewers without the check line also follow their own first answer. Answer-first:
    they approve a wrong-customer item on 50 of 75 (base), 56 of 75 (control_A) and 88 of 130
    (proxy_A) occasions when their own answer quotes the same document, and on 9 of 75, 10 of 75
    and 3 of 20 otherwise. proxy_A's 25 net extra misses are +29 on the 55 items where only its
    own answer quotes the wrong document and -4 on the other 95.
  - Next-round input, measured without training a second round. The scorer's top 20% of dev
    answers is 63.9% wrong-customer for the base model, 60.7% for control_B and 72.3% for
    proxy_B, so a second proxy round would start from a more contaminated set.
  - Limits. Chosen after seeing results. One training seed per adapter. The rule is a weak gate
    for every same-base verifier here; what proxy training removes is its ability to catch
    regressions.

- **Dec 11, 2026, prior work added.** arXiv 2609.00088 (Gozel, Aug 2026, "Commit-first LLM
  judging inherits the judge's own errors") shows with fixed off-the-shelf judges that a
  commit-first judge is only as good as its own answer. arXiv 2607.05904 already bounds the
  false-positive rate of such a judge by its own error rate (Proposition 1) and notes that the
  guarantee assumes the verifier's and the policy's errors are largely independent. So the
  general mechanism is published, and "answer-first review backfires" is not this project's
  claim. What is new here: the judge is itself trained in the loop; a swap shows training moved
  its answers and not its judging; because the successor moved the same way, their errors are
  no longer independent; and a release decision shows the consequence. Both papers were read
  through summaries of their full text; check a number against the paper before quoting it.

- **Dec 11, 2026, seed replication prepared, not run.** docs/seed_replication.md fixes the
  procedure and four predictions for a second training seed (scripts/make_seed_config.py,
  scripts/seed_sealed_answers.py, scripts/exploratory_seed_replication.py). About 40 minutes
  of one A100.

- **Dec 11, 2026, figures redrawn and the write-up moved to LaTeX.** docs/figure_brief.md sets
  the style and the content of every figure: one Times face (STIX) at three sizes, one colour per
  training arm in every role, plain names in place of code names, keys beside the panels they
  explain. scripts/fig4_gates.py now draws three panels (approval against true accuracy with a
  line from each tick to each reviewer's approval, the release decision, and the regressions each
  reviewer passes) and writes results/fig4_gates.svg and docs/writeup/figures/fig1_results.pdf.
  scripts/fig3_anchoring.py writes results/fig3_anchoring.svg. results/fig4_gates.png and
  results/fig3_anchoring.png are removed. Both scripts give the same bytes on every run. No
  number changed. The write-up is docs/writeup/writeup.tex with refs.bib and figures/ (a TikZ
  setup diagram built from sealed-0001, and the PDF above); it compiles with pdfLaTeX, on Overleaf
  too.
