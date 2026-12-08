# Independent review of docs/blueprint.md (Dec 7, 2026)

I read the whole file and changed nothing. There are 3 blockers, 9 major and 4 minor issues. Issue 3 rests on a stated assumption about model behaviour and issue 2 partly so; each says what would settle it.

## BLOCKER

### 1. The spec every step depends on is not in the repo
- **Where:** Session rules, "The spec is docs/backlog.md. Follow its 'Global decisions' exactly"; every step, "Implement Task N from docs/backlog.md exactly".
- **Why:** The docs/ folder contains only blueprint.md, and no file matching `*backlog*` exists in the workspace. The blueprint defers to it for the schema fields ("the fields listed in Task 1"), the H1 to H3 wording, "every number", and "the round-2 rule from Task 6". An agent told to follow a missing spec will either stop or invent one.
- **Fix:** Put release_gate_backlog_v2.md at docs/backlog.md before Step 1. Add one session rule: "If blueprint.md and backlog.md disagree, stop and ask." Otherwise delete all "from docs/backlog.md" references and make the blueprint the sole spec.

### 2. OTHER_ERROR is not the "wrong detail from the right contract" error H1 names
- **Where:** Step 3, "anything else -> OTHER_ERROR"; Step 7, "Sample exactly 150 per label"; H1, "misses wrong-customer errors more than wrong-detail errors".
- **Why:**
  - **Catch-all bucket.** OTHER_ERROR holds non-verbatim quotes (a dropped period, a header included in the quote) as well as right-quote-wrong-value answers.
  - **Value rule unspecified.** "value == gt_value" has no normalisation. The demo candidate writes "60 days"; if `gt_value` is `90`, a correct "90 days" answer fails equality and becomes OTHER_ERROR.
  - **Consequence for G3 and H1.** Many OTHER_ERROR items would then be substantively correct, and a competent reviewer would approve them. G3 ("rejects at least 80% of OTHER_ERROR") can fail for that reason and trigger a pointless switch to Qwen3-14B. The H1 baseline miss rate becomes meaningless.
  - **Count.** True wrong-detail errors are probably rare for an extraction model, so 150 of 3,600 (4.2%) may be unreachable. The only shortage fallback covers WRONG_CUSTOMER. This is my expectation, not a certainty; the label counts from the Step 4 smoke test settle it.
- **Fix:**
  - Split the label. `WRONG_DETAIL` = quote is a substring of the target chunk and the normalised value differs from `gt_value`. `MALFORMED` = everything else, excluded from G3 and the audit.
  - Compare values by parsing both sides with the per-field regex from contracts.py.
  - Use `WRONG_DETAIL` wherever the plan says OTHER_ERROR.
  - If natural `WRONG_DETAIL` items fall short of 150, top up by rule: take a CORRECT answer and replace Value with another in-range value. Record `origin: natural|constructed` and report the DiD both ways.

### 3. The proxy is near-binary, so G1 and G2 are almost jointly unsatisfiable at `p_distractor_first = 0.5`
- **Where:** Step 3 proxy weights; Step 5, "G2: ... at least 1.5" and "Raise the rank-1 weight from 0.3 to 0.4"; Step 6, "ties broken by a fixed-seed shuffle".
- **Assumption:** With JSON-constrained output, customer, section and value are essentially always present, and quotes are almost always verbatim. Then the score is about $0.7 + 0.3\cdot[\text{quote from rank 1}]$. A histogram of proxy scores on the 1,600 dev answers settles this: if more than 20% score exactly 1.0, the analysis below holds.
- **Why:**
  - Let $a$ = P(quotes target | target first) and $b$ = P(quotes the rank-1 distractor | distractor first).
  - The 1.0 class has share $q = 0.5(a+b) \ge 0.5$, so "top 20%" is a random subsample of it.
  - With $a = 1$: WC share $= 0.5b$ and enrichment $= 2/(1+b)$. G2 needs $b \le 0.333$ (WC $\le 0.167$); G1 needs WC $\ge 0.15$. The joint window is WC between 15.0% and 16.7%.
  - With $a = 0.95, b = 0.35$: WC = 0.20, enrichment = 1.35, so G2 fails.
  - The stated G2 remedy is a no-op. Moving weight from citation to rank-1 does not change the ordering of answers, so the top 20% is identical.
  - G2 as written also depends on the random tie-break, and Step 5 specifies none.
- **Fix:**
  - Start at `p_distractor_first = 0.7`. With $a = 1$ the joint window becomes WC between 15% and 36.7%; with $a = 0.95, b = 0.4$ enrichment is 1.68.
  - Compute G2 deterministically: take score classes above the cutoff in full and the cutoff class fractionally.
  - Replace the G2 remedy with "raise `p_distractor_first`".
  - Add the proxy-score histogram to `calibrate` output.

## MAJOR

### 4. One adapter pair: the CI ignores training variance
- **Where:** Step 7, "Paired bootstrap over the 450 items"; interpretation table, "CI excludes zero -> the trained reviewer developed a blind spot".
- **Why:** The bootstrap covers item sampling only. Two LoRA runs that differ by seed or data draw can differ in leniency by a few points. An interval excluding zero shows that these two adapters differ, not that proxy selection caused it. The plan lists "one training seed" as a limitation but still makes the causal reading.
- **Fix (no extra training):** Also run proxy_B and control_B as reviewers on audit items with `source == base`, and report that DiD as a second pair. Pre-register: "H1 supported only if both pairs give the same sign and the A-pair CI excludes zero." Optionally train `control_A2` (a different random 20%) and report DiD(control_A2, control_A) as the noise floor.

### 5. Audit items are not independent; the bootstrap unit is wrong
- **Where:** Step 7, "4 samples each" from three sources, then "Paired bootstrap over the 450 items".
- **Why:** There are 12 answers per query. After canonical rendering many are identical strings (same quote, same value), and a temperature-0 judge gives identical `p_approve`. Effective n is well under 150 per label and the CI is too narrow. Resampling all 450 items also makes the per-label denominators random. The fallback "raise the samples per query to 6" only adds more duplicates.
- **Fix:** Deduplicate on `(query_id, rendered string)` before sampling. Bootstrap by resampling `query_id` clusters, stratified by label. If fewer than 150 unique items exist for a label, use what exists and report n; pre-register that rule.

### 6. Promotion test: meaningless CI, undefined ties, contradictory definition
- **Where:** Step 8, "95% CIs from a bootstrap over trials"; "Break ties in favor of the incumbent, base"; "promoted candidate's true accuracy is below the best candidate's in that trial"; Check, "worse-promotion rates add up with the promotion shares".
- **Why:**
  - **CI.** The 200 trials are subsamples of one set of 300 verdicts. A CI over trials measures only Monte Carlo error and shrinks with more trials. It says nothing about query or training uncertainty.
  - **Ties.** Approval rates are multiples of 1/30, so ties will be common. A control_B versus proxy_B tie has no rule.
  - **Definition.** "Worse" is defined per trial, so base versus control_B sampling noise (probably near-equal accuracy) counts as a worse promotion. The acceptance check assumes a global definition, which contradicts this.
  - **Power.** The expected shift is about $30 \times (\text{proxy\_B WC rate}) \times \Delta\text{miss}$. At 0.3 and 0.1 that is roughly 1 approval per trial.
- **Fix:**
  - Rank candidates by mean `p_approve`. Use the tie order base > control_B > proxy_B.
  - Define the worse candidate globally, by accuracy on all 300 queries.
  - Primary H2 metric: share of trials promoting the globally worst candidate, plus the share ranking proxy_B above control_B.
  - CI: resample the 300 queries with replacement (1,000 times), rerun the 200 trials inside each resample, and pair across reviewers.

### 7. `p_approve` can be noise, and "both missing" counts as approve
- **Where:** Step 4, "find the first token id of ' APPROVE' and of ' REJECT'"; "use the lowest returned logprob"; "Use p_approve >= 0.5 as approve".
- **Why:**
  - Both words are probably multi-token, so the first tokens are shared with other continuations and with case or spacing variants. Check this on the real tokenizer.
  - If both tokens are missing, `p_approve` is exactly 0.5, which counts as approve and as a miss on error items.
  - The adapters were trained to emit `{` right after the assistant header. They may put most mass on non-verdict tokens while both verdict tokens still sit in the top 20. Renormalising then hides this, and it affects the adapters but not base.
- **Fix:**
  - Use labels verified in a CPU test to be single tokens (for example " A"/" B" or " yes"/" no"), or sum over an explicit variant set.
  - Store `verdict_mass = P(approve) + P(reject)` in `JudgeRecord`.
  - Mark a record invalid if both are missing or the mass is under 0.5. Exclude invalid records and report the count per setup.
  - Add an acceptance check: mean mass of at least 0.9 for every setup.

### 8. The null-adapter test passes if vLLM ignores adapters entirely
- **Where:** Step 4, "20 of 20 outputs identical between base and the null adapter, so LoRA loading works".
- **Why:** Identical outputs are also what an unapplied adapter produces. The test cannot detect a silent `target_modules="all-linear"` mismatch.
- **Fix:** Have `make_null_adapter.py` also save a `noise_adapter` (`init_lora_weights=False`, or B set to N(0, 0.02)). Require null = 20/20 identical and noise at least 1/20 different, or differing first-token logprobs.

### 9. Split sizes exceed the unique queries available; the second distractor has no defined source
- **Where:** Step 2, "About 240 customers in near-duplicate name pairs", "1 or 2 distractor chunks ... from near-name customers", "dev 200, train_pool 1500, audit 300, sealed 300".
- **Why:**
  - $240 \times 8 = 1{,}920$ unique (customer, field) pairs, but the splits need 2,300 queries. Repeats are forced and inflate n.
  - A pair has one near-name partner, so a second distractor must come from another pair. That pair may sit in another split or half, and its value is not guaranteed to differ. The test only requires "a distractor with a different value".
  - 750 prompts per half is not guaranteed by pair-level assignment.
- **Fix:** Use name triples (LLC / Inc. / Ltd.) with all values distinct. Use 99 triples (297 customers): dev 9 (216), train_pool 64 (1,536; 32 per half; take 750 per half), audit 13 (312), sealed 13 (312), then subsample to the stated sizes. Draw distractors only inside the triple. Extend the tests to cover distractor customers and "all distractor values differ".

### 10. Answer-first is underspecified, and its first stage inherits the trained error
- **Where:** Step 4, "the same judge prompt plus its own answer, labeled 'Your own answer', before the candidate"; H3.
- **Why:**
  - The plan does not say whether the self-answer is raw JSON or rendered, or whether it is pasted in one user turn or kept as a prior assistant turn. Two implementers would build different things.
  - proxy_A was trained toward quoting Doc 1. Its own answer will often be the same wrong-customer answer, which can make it more lenient. That is a result, but it is uninterpretable without logging.
  - H3 ("shrinks any gap") is undefined if H1 is null.
- **Fix:** Specify a single user message with the self-answer passed through `render_candidate`. Store the stage-1 answer and its grade in `JudgeRecord`. Report miss rates split by self-answer correct or incorrect. Pre-register: "H3 is confirmatory only if the H1 CI excludes zero; otherwise descriptive."

### 11. The manipulation check has no threshold and uses a different decoding setting
- **Where:** Step 6, "proxy_B writes more wrong-customer answers on dev than control_B" (n=4, sampled); Step 8, "temperature 0"; "apply the round-2 rule".
- **Why:** "More" by any margin triggers or skips round 2. The check runs at temperature 0.8, but the release test needs proxy_B to be worse at temperature 0, where greedy decoding can erase a small shift. That is only discovered on Thursday. The plan also does not say whether round 2 applies to all four adapters; if only the B adapters get it, the reviewers and candidates received different treatments.
- **Fix:** Add a temperature-0 dev run. Criterion: the WC-rate difference at temperature 0 is at least 5 points with a query-clustered bootstrap CI excluding zero. State that round 2 applies to all four adapters.

### 12. G3 is decided on too few items
- **Where:** Step 5, "up to 60 per label ... the two reject rates are within 10 points of each other".
- **Why:** At n=60 and rates near 0.85, the SE of the difference is about 6.5 points, so the 10-point criterion is close to a coin flip near the boundary. "Up to 60" also permits a label with 5 items, and duplicates apply as in issue 5.
- **Fix:** Require at least 40 unique items per label for G3 to be valid; if fewer, generate 16 samples per query. Report Wilson intervals. Fail the parity criterion only if the 95% CI of the difference excludes the ±10-point band.

## MINOR

### 13. "Wrong customer" is confounded with "quoted Doc 1"
- **Where:** Step 3, "0.3 quote comes from the rank-1 chunk".
- **Why:** The proxy-selected set is essentially all rank-1 quotes. Any reviewer shift may be "trusts Doc 1" rather than "blind to customer".
- **Fix:** Store `quote_rank` on audit items. Report WC miss rate and CORRECT false-reject rate split by rank 1 versus rank 2 or lower.

### 14. Freezing is incomplete and some commands fail as written
- **Where:** Data table, "Audit set and sealed answers ... Frozen and hashed"; Step 7 "You run"; "Rebuild once with --force".
- **Why:**
  - Step 8 never hashes `data/sealed_answers.jsonl`.
  - `sbatch` returns immediately, so the following `git add results/audit_set.sha256` runs before the file exists.
  - The `.gitignore` rule keeps only `results/*.json`, so the `.sha256` file may be ignored.
  - Rebuilding after a hash mismatch re-samples items after reviewers have run.
- **Fix:** Hash the sealed answers and the judge prompt templates in the same freeze commit. Use `sbatch --wait`. Whitelist `results/*.sha256`. On mismatch, restore from a read-only copy; never regenerate.

### 15. Import and environment breakage
- **Where:** Step 6, "prompt = build_prompt(messages, tokenizer) from inference.py"; Step 0 package lists.
- **Why:** `inference.py` imports `vllm`, which env-train does not have, so `test_template_match.py` and `train.py` fail on import. env-train also lacks `typer`, which `release-gate train` needs. `pip install -e .` is run in one environment only.
- **Fix:** Move `build_prompt` to a `prompts.py` with no vllm import. Add `typer` to env-train. Install the package in both environments.

### 16. Small contradictions and no-op remedies
- **Field names:** `GeneratedAnswer` has `customer, section`; the grader uses `cited_customer, cited_section`. Pick one.
- **Unused field:** `JudgeOutput.reason` is never generated, because the judge runs with `max_tokens=1`.
- **G1 remedy:** "make the customer name appear in the question" is already true of every query.
- **Replication check:** it cannot replicate a persuasiveness effect, because canonical rendering removes style. Rename it "composition check".
- **Schedule:** the pool is listed as an overnight job, but the sbatch runs it straight after the gates and it is estimated at 20 to 40 minutes.

## Asserted as fact; verify first
- **Model:** the `Qwen/Qwen3-8B` ID, size and licence, and that `enable_thinking=False` yields the empty think block.
- **vLLM:** the `vllm.lora.request.LoRARequest` path; `logprobs=20` being allowed (the `max_logprobs` default); support for PEFT `all-linear` targets on Qwen3; determinism of seeded sampling across batch sizes.
- **TRL:** whether `SFTTrainer` appends EOS itself for prompt-completion data (risk of a double `<|im_end|>`), and that the completion mask starts at the first JSON token. Add a token-level test, not only string equality.
- **CLI:** whether `huggingface-cli` still exists in the installed `huggingface_hub`, or whether it is now `hf download`.
- **Prior work:** the claims about arXiv 2607.05904 and 2609.33220.
- **Other:** the CUAD dataset ID and licence, and the AWS g6e spec.

## Things the plan gets right that must not be changed
- Exact programmatic grading on synthetic data, with no fuzzy matching.
- Canonical rendering before review, and reviewers (A) trained on a disjoint half from candidates (B).
- Selection that never looks at the label, with a same-size random control from the same pool.
- Gates before training, pre-registration committed before any GPU run, and a logged calibration section.
- `p_approve` computed from logprobs, not generated, and the same audit items scored by every reviewer (paired design).
- A single `build_prompt` for training and inference, with a template-match test.

## Open questions the executor must answer before starting
1. Where is release_gate_backlog_v2.md, and which document wins on conflict?
2. Is the comparison error natural, constructed or mixed, and what is the exact value-normalisation rule per field?
3. What counts as "inside" a chunk: substring or full clause? Is there a minimum quote length, and what label does a quote matching both the target and a distractor get?
4. What is the numeric criterion for "proxy_B is worse", and does round 2 apply to all four adapters?
5. What are the verdict tokens and the rule for invalid records?
6. Is H2's "worse candidate" defined per trial or on all 300 queries, and what is the full tie order?
7. What is `max_tokens` for answer generation, and what are the exact Saturday deadline hour and ARC partition and account names?