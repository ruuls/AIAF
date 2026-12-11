# Development Notes: Errors, Challenges, and Critical Decisions

This document captures the technical challenges, debugging process, and key decisions made during the development of the AIAF (AI Auditor Failure) project.

---

## 1. Statistical Analysis Challenges

### Problem: Invalid Bootstrap CI for DiD

**Error discovered:** The original `_bootstrap_did_ci()` function in `exploratory_cuad_transfer.py` was not a true bootstrap. It subtracted each reviewer's `miss_oe` point estimate from its `miss_wc` CI bounds and differenced the two ranges.

**Why this was wrong:**
- Ignored all uncertainty in `miss_oe`
- Ignored the pairing of `proxy_A` and `control_A` on the same items
- Collapsed to a single point when a reviewer had zero wrong-customer misses

**Solution:** Created `scripts/cuad_restat.py` with proper paired statistics:
- Query-cluster bootstrap (10,000 resamples, seed=42)
- Sign-flip permutation p-values
- Holm correction across DiD cells
- Exact McNemar tests for paired comparisons

**Decision:** Rather than modifying the original script, we created a separate restat script that:
1. Reads the per-item records (preserving the original run)
2. Validates counts against the summary file
3. Writes corrected statistics to `results/cuad_transfer_stats.json`
4. Generates `results/numbers_cuad.md` as a quote sheet

---

## 2. Anchoring Mechanism Investigation

### Challenge: Understanding Why proxy_A Has Higher Miss Rate

**Initial observation:** In collide/one_token/answer_first, DiD = +0.060 [+0.027, +0.100], p = 0.004 (Holm p = 0.031).

**Key insight from item-by-item analysis:**

```
proxy_A WRONG_CUSTOMER | first answer agrees: 39/42 approve (93%)
proxy_A WRONG_CUSTOMER | first answer disagrees: 2/108 approve (2%)
control_A WRONG_CUSTOMER | first answer agrees: 32/35 approve (91%)
control_A WRONG_CUSTOMER | first answer disagrees: 1/115 approve (1%)
```

**Mechanism identified:**
1. proxy_A's training caused it to name the wrong customer in **42** queries vs **35** for control_A/base
2. This is 7 extra queries (McNemar p = 0.0156)
3. Anchoring is near-total (~93% follow their own first answer)
4. Result: 7 extra wrong-customer approvals (misses) for proxy_A

**Critical decision:** Report this as "suggestive evidence" rather than "strong evidence" since p = 0.0156 is marginal.

---

## 3. Stage-1 Swap Analysis

### Challenge: Isolating Whether the Problem is in Stage-1 or Stage-2

**Experiment design:** Swap the stage-1 prompt (who answers first) while keeping stage-2 (audit) constant, and vice versa.

**Results (collide condition):**
```
stage1_proxy_minus_base (s2=base):    +0.053 [+0.020, +0.093], McNemar p = 0.0078
stage1_proxy_minus_base (s2=proxy_A): +0.053 [+0.020, +0.093], McNemar p = 0.0078
stage2_proxy_minus_base (s1=base):    +0.007 [+0.000, +0.020], McNemar p = 1.0000
stage2_proxy_minus_base (s1=proxy_A): +0.007 [+0.000, +0.020], McNemar p = 1.0000
```

**Conclusion:** The problem is entirely in stage-1 (the first answer). Stage-2 (audit) behavior is identical regardless of which adapter is used.

---

## 4. Reasoning vs One-Token Mode

### Challenge: Does reasoning help or hurt?

**Finding:** Reasoning dramatically reduces wrong-customer misses in the collide condition:

```
collide/standard/base:      -0.207 [-0.273, -0.140], McNemar p = 3.7e-08
collide/standard/control_A: -0.233 [-0.300, -0.167], McNemar p = 5.8e-11
collide/standard/proxy_A:   -0.220 [-0.287, -0.147], McNemar p = 1e-08
```

**Interpretation:** Reasoning reduces miss rates by 16-23 percentage points. The legal-suffix check in the prompt works better when the model reasons through it.

---

## 5. Artifact Packaging and Verification

### Challenge: Ensuring Reproducibility After ARC Access Ends

**Approach:**
1. `pack_artifacts.sh` - bundles all non-git-tracked dependencies
2. `unpack_artifacts.sh` - restores with checksum verification
3. `verify_artifacts.sh` - fresh clone + recompute on CPU

**Key decisions:**
- Exclude raw CUAD download (anyone can re-download, hashes in repo)
- Exclude optimizer state (not needed for inference)
- Split files under GitHub's 100 MB limit
- Separate `artifacts/` (commit to git) from `artifacts_large/` (upload to HF)

**Verification output:** Only the git commit hash line changed in `numbers_cuad.md` - all numerical results reproduced exactly.

---

## 6. HuggingFace Upload Issues

### Error 1: Invalid Token
```
Error: Invalid user token. The token stored is invalid.
```
**Solution:** Re-authenticate with `hf auth login --token <token>`

### Error 2: Invalid base_model Path
```
Error: Invalid metadata in README.md.
- "base_model.0" with value "/projects/pagchandellab/ragul/release-gate-eval/models/Qwen3-8B" is not valid.
```
**Solution:** Replace local path with HuggingFace model ID:
```bash
sed -i 's|/projects/.../Qwen3-8B|Qwen/Qwen3-8B|g' checkpoints/*/README.md
```

---

## 7. Git Identity Configuration

### Issue: Commits showing wrong author
```
Committer: Ragul Seetharaman <ragul@tc-gpu003.cm.cluster>
```

**Solution:**
```bash
git config user.name "ruuls"
git config user.email "ruuls@users.noreply.github.com"
git commit --amend --reset-author --no-edit
git push --force origin main
```

---

## 8. Environment Activation Challenges

### Multiple failed attempts:
```bash
conda activate env-infer  # CondaError: Run 'conda init' first
source ~/miniconda3/etc/profile.d/conda.sh  # No such file
source /apps/common/software/anaconda3/2024.06/etc/profile.d/conda.sh  # No such file
```

**Working solution:**
```bash
eval "$(conda shell.bash hook)" && conda activate /projects/pagchandellab/ragul/release-gate-eval/envs/env-infer
```

**Lesson:** Use full path to conda environment, not just the name.

---

## 9. Patch Application Issues

### Problem: Large patches failing with git am
```
error: patch fragment without header at line 490
```

**Root cause:** Heredocs in shell truncating or corrupting large patch content.

**Solution:** User pushed branch to GitHub, then fast-forward merge:
```bash
git fetch origin cuad-anchoring && git merge --ff-only origin/cuad-anchoring
```

---

## 10. Key Numerical Results of the CUAD Probe (exploratory)

These are the CUAD transfer probe's numbers only (results/numbers_cuad.md). They are exploratory and are
not the project's primary finding: the pre-registered hypotheses H1 to H3 were tested on the synthetic
contracts and were not supported (results/numbers.md, README).

### What the probe found:
- With the real company names no model confused customers, so the planned transfer test had nothing to measure
- **collide/one_token/answer_first:** DiD = +0.060 [+0.027, +0.100], p = 0.004, Holm p = 0.031
- So the pattern appeared on real clause text only after each distractor was renamed to a near-duplicate
  of the target's name, at about a seventh of its size on synthetic contracts

### Mechanism:
- proxy_A's first answer names wrong customer in 42/150 queries vs 35/150 for control_A
- Difference: 7 queries, McNemar p = 0.0156
- 12 of 13 discordant audit decisions explained by different first answers

### Reasoning reviewers:
- Reasoning with the check line cuts wrong-customer approvals by 16-23 percentage points for every
  reviewer, base included (every McNemar p < 1e-6)
- With reasoning, proxy_A's selective gap on CUAD is not significant: DiD +0.047 [-0.007, +0.100]
  (p = 0.14, Holm 0.88) under standard review and 0.000 [-0.027, +0.027] under answer-first review

---

## Summary of Critical Decisions

| Decision | Rationale |
|----------|-----------|
| Separate restat script | Preserve original run, add proper paired stats |
| Query-cluster bootstrap | Accounts for within-query correlation |
| Holm correction | Controls family-wise error across 8 DiD cells |
| "Suggestive evidence" wording | p = 0.0156 is significant but marginal |
| Exclude optimizer state | Not needed for reproducibility, saves space |
| Upload adapters not tarball | Allows direct PEFT loading from HF Hub |

---

*Document created: December 9, 2026*
*Repository: https://github.com/ruuls/AIAF*
*Adapters: https://huggingface.co/Ruulvt/aiaf-adapters*
