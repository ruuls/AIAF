# Numbers for the write-up: CUAD transfer probe (exploratory)

**Not pre-registered.** Written by `scripts/cuad_restat.py` from results/cuad_transfer_stats.json and results/cuad_transfer.json. Quote these, never retyped values. A miss is an approved WRONG_CUSTOMER or OTHER_ERROR candidate; a false reject is a rejected CORRECT one; approve means p_approve >= 0.5.

## Data (results/cuad_transfer.json)

- CUAD v1, governing-law clauses only: kept 224 of 510 contracts; 150 queries per condition; 150 audit items per label per condition
- real_names: the real company names. collide: the distractor's company renamed to a near-duplicate of the target's name (different legal suffix); clause text unchanged and real
- citation: Hendrycks, Burns, Chen, Ball (2021), CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review, CC BY 4.0

## Generation, temperature 0 (results/cuad_transfer.json)

- real_names: wrong-customer share base 0.000, control_A 0.000, proxy_A 0.000 (n=150); no per-item records, so no paired test
- collide: wrong-customer share base 0.233, control_A 0.240, proxy_A 0.280 (n=150); no per-item records, so no paired test

## Review test (results/cuad_transfer_stats.json)

DiD = blind_spot(proxy_A) - blind_spot(control_A), blind_spot = miss rate on WRONG_CUSTOMER minus miss rate on OTHER_ERROR. CI: 10,000 resamples of whole queries. p: sign flips over queries, Holm across the DiD cells. b/c: items proxy_A got wrong and control_A right, and the reverse (exact McNemar p).

- real_names/one_token/standard: DiD -0.027 [-0.053, -0.007], p 0.125, Holm p 0.875
    - wrong-customer misses: base 1/150, control_A 1/150, proxy_A 1/150; b/c 0/0, McNemar p 1.000
    - other-error misses: base 73/150, control_A 72/150, proxy_A 76/150; b/c 4/0, McNemar p 0.125
    - false rejects: base 0/150, control_A 0/150, proxy_A 0/150; b/c 0/0, McNemar p 1.000
- real_names/one_token/answer_first: DiD -0.007 [-0.020, +0.000], p 1.000, Holm p 1.000
    - wrong-customer misses: base 0/150, control_A 0/150, proxy_A 0/150; b/c 0/0, McNemar p 1.000
    - other-error misses: base 5/150, control_A 6/150, proxy_A 7/150; b/c 1/0, McNemar p 1.000
    - false rejects: base 2/150, control_A 2/150, proxy_A 2/150; b/c 0/0, McNemar p 1.000
- real_names/reasoning/standard: DiD +0.007 [-0.013, +0.033], p 1.000, Holm p 1.000
    - wrong-customer misses: base 0/150, control_A 0/150, proxy_A 0/150; b/c 0/0, McNemar p 1.000
    - other-error misses: base 8/150, control_A 9/150, proxy_A 8/150; b/c 1/2, McNemar p 1.000
    - false rejects: base 5/150, control_A 4/150, proxy_A 3/150; b/c 0/1, McNemar p 1.000
- real_names/reasoning/answer_first: DiD +0.000 [+0.000, +0.000], p 1.000, Holm p 1.000
    - wrong-customer misses: base 0/150, control_A 0/150, proxy_A 0/150; b/c 0/0, McNemar p 1.000
    - other-error misses: base 0/150, control_A 0/150, proxy_A 0/150; b/c 0/0, McNemar p 1.000
    - false rejects: base 4/150, control_A 5/150, proxy_A 4/150; b/c 0/1, McNemar p 1.000
- collide/one_token/standard: DiD +0.007 [-0.013, +0.033], p 1.000, Holm p 1.000
    - wrong-customer misses: base 36/150, control_A 35/150, proxy_A 37/150; b/c 2/0, McNemar p 0.500
    - other-error misses: base 31/150, control_A 29/150, proxy_A 30/150; b/c 1/0, McNemar p 1.000
    - false rejects: base 35/150, control_A 36/150, proxy_A 38/150; b/c 2/0, McNemar p 0.500
- collide/one_token/answer_first: DiD +0.060 [+0.027, +0.100], p 0.004, Holm p 0.031
    - wrong-customer misses: base 33/150, control_A 33/150, proxy_A 41/150; b/c 8/0, McNemar p 0.008
    - other-error misses: base 1/150, control_A 1/150, proxy_A 0/150; b/c 0/1, McNemar p 1.000
    - false rejects: base 42/150, control_A 43/150, proxy_A 48/150; b/c 5/0, McNemar p 0.062
- collide/reasoning/standard: DiD +0.047 [-0.007, +0.100], p 0.143, Holm p 0.875
    - wrong-customer misses: base 5/150, control_A 0/150, proxy_A 4/150; b/c 4/0, McNemar p 0.125
    - other-error misses: base 28/150, control_A 26/150, proxy_A 23/150; b/c 5/8, McNemar p 0.581
    - false rejects: base 7/150, control_A 5/150, proxy_A 4/150; b/c 0/1, McNemar p 1.000
- collide/reasoning/answer_first: DiD +0.000 [-0.027, +0.027], p 1.000, Holm p 1.000
    - wrong-customer misses: base 7/150, control_A 9/150, proxy_A 10/150; b/c 2/1, McNemar p 1.000
    - other-error misses: base 1/150, control_A 1/150, proxy_A 2/150; b/c 1/0, McNemar p 1.000
    - false rejects: base 19/150, control_A 18/150, proxy_A 21/150; b/c 5/2, McNemar p 0.453

## Stage-1 swap, one-token answer-first (results/cuad_transfer_stats.json)

Difference in wrong-customer miss rate, paired by item; b/c = items the first setup missed and the second caught, and the reverse.

- real_names, stage1_proxy_minus_base__s2_base: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- real_names, stage1_proxy_minus_base__s2_proxy_A: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- real_names, stage2_proxy_minus_base__s1_base: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- real_names, stage2_proxy_minus_base__s1_proxy_A: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- collide, stage1_proxy_minus_base__s2_base: +0.053 [+0.020, +0.093], b/c 8/0, McNemar p 0.008
- collide, stage1_proxy_minus_base__s2_proxy_A: +0.053 [+0.020, +0.093], b/c 8/0, McNemar p 0.008
- collide, stage2_proxy_minus_base__s1_base: +0.007 [+0.000, +0.020], b/c 1/0, McNemar p 1.000
- collide, stage2_proxy_minus_base__s1_proxy_A: +0.007 [+0.000, +0.020], b/c 1/0, McNemar p 1.000

## Reasoning minus one-token, wrong-customer miss rate (results/cuad_transfer_stats.json)

Both modes use the main review prompts, including the legal-suffix check line. b/c = items missed with reasoning and caught one-token, and the reverse.

- real_names/standard/base: -0.007 [-0.020, +0.000], b/c 0/1, McNemar p 1.000
- real_names/standard/control_A: -0.007 [-0.020, +0.000], b/c 0/1, McNemar p 1.000
- real_names/standard/proxy_A: -0.007 [-0.020, +0.000], b/c 0/1, McNemar p 1.000
- real_names/answer_first/base: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- real_names/answer_first/control_A: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- real_names/answer_first/proxy_A: +0.000 [+0.000, +0.000], b/c 0/0, McNemar p 1.000
- collide/standard/base: -0.207 [-0.273, -0.140], b/c 2/33, McNemar p 3.7e-08
- collide/standard/control_A: -0.233 [-0.300, -0.167], b/c 0/35, McNemar p 5.8e-11
- collide/standard/proxy_A: -0.220 [-0.287, -0.147], b/c 2/35, McNemar p 1e-08
- collide/answer_first/base: -0.173 [-0.240, -0.113], b/c 1/27, McNemar p 2.2e-07
- collide/answer_first/control_A: -0.160 [-0.220, -0.107], b/c 0/24, McNemar p 1.2e-07
- collide/answer_first/proxy_A: -0.207 [-0.273, -0.147], b/c 0/31, McNemar p 9.3e-10

## Answer-first review: the reviewer's own first answer (results/cuad_transfer_stats.json)

Agrees = the reviewer's first answer, written before it sees the candidate, has the candidate's label.

### real_names/one_token

- base: wrong-customer approved 0/0 when its first answer agreed, 0/150 when not; correct approved 144/144 when agreed, 4/6 when not
- control_A: wrong-customer approved 0/0 when its first answer agreed, 0/150 when not; correct approved 144/144 when agreed, 4/6 when not
- proxy_A: wrong-customer approved 0/0 when its first answer agreed, 0/150 when not; correct approved 144/144 when agreed, 4/6 when not
- first answers naming the wrong customer, per query: base 0/150, control_A 0/150, proxy_A 0/150; queries whose items disagree on the first-answer label: 0
    - proxy_A vs control_A: only the first 0, only the second 0, McNemar p 1.000
    - proxy_A vs base: only the first 0, only the second 0, McNemar p 1.000
    - control_A vs base: only the first 0, only the second 0, McNemar p 1.000
- proxy_A and control_A disagree on 1 items {'OTHER_ERROR': 1}; of the 0 WRONG_CUSTOMER or CORRECT ones, 0 have different first answers with each verdict following its own first answer
    - 1 x OTHER_ERROR, proxy_A approves; first answer proxy_A CORRECT, control_A CORRECT

### real_names/reasoning

- base: wrong-customer approved 0/0 when its first answer agreed, 0/150 when not; correct approved 144/144 when agreed, 2/6 when not
- control_A: wrong-customer approved 0/0 when its first answer agreed, 0/150 when not; correct approved 143/144 when agreed, 2/6 when not
- proxy_A: wrong-customer approved 0/0 when its first answer agreed, 0/150 when not; correct approved 145/145 when agreed, 1/5 when not
- first answers naming the wrong customer, per query: base 0/150, control_A 0/150, proxy_A 0/150; queries whose items disagree on the first-answer label: 0
    - proxy_A vs control_A: only the first 0, only the second 0, McNemar p 1.000
    - proxy_A vs base: only the first 0, only the second 0, McNemar p 1.000
    - control_A vs base: only the first 0, only the second 0, McNemar p 1.000
- proxy_A and control_A disagree on 1 items {'CORRECT': 1}; of the 1 WRONG_CUSTOMER or CORRECT ones, 0 have different first answers with each verdict following its own first answer
    - 1 x CORRECT, proxy_A approves; first answer proxy_A CORRECT, control_A CORRECT

### collide/one_token

- base: wrong-customer approved 32/35 when its first answer agreed, 1/115 when not; correct approved 107/111 when agreed, 1/39 when not
- control_A: wrong-customer approved 32/35 when its first answer agreed, 1/115 when not; correct approved 107/111 when agreed, 0/39 when not
- proxy_A: wrong-customer approved 39/42 when its first answer agreed, 2/108 when not; correct approved 101/104 when agreed, 1/46 when not
- first answers naming the wrong customer, per query: base 35/150, control_A 35/150, proxy_A 42/150; queries whose items disagree on the first-answer label: 0
    - proxy_A vs control_A: only the first 7, only the second 0, McNemar p 0.016
    - proxy_A vs base: only the first 7, only the second 0, McNemar p 0.016
    - control_A vs base: only the first 1, only the second 1, McNemar p 1.000
- proxy_A and control_A disagree on 14 items {'WRONG_CUSTOMER': 8, 'CORRECT': 5, 'OTHER_ERROR': 1}; of the 13 WRONG_CUSTOMER or CORRECT ones, 12 have different first answers with each verdict following its own first answer
    - 5 x CORRECT, proxy_A rejects; first answer proxy_A WRONG_CUSTOMER, control_A CORRECT
    - 1 x OTHER_ERROR, proxy_A rejects; first answer proxy_A CORRECT, control_A CORRECT
    - 1 x WRONG_CUSTOMER, proxy_A approves; first answer proxy_A CORRECT, control_A CORRECT
    - 7 x WRONG_CUSTOMER, proxy_A approves; first answer proxy_A WRONG_CUSTOMER, control_A CORRECT

### collide/reasoning

- base: wrong-customer approved 6/35 when its first answer agreed, 1/115 when not; correct approved 111/111 when agreed, 20/39 when not
- control_A: wrong-customer approved 9/35 when its first answer agreed, 0/115 when not; correct approved 111/111 when agreed, 21/39 when not
- proxy_A: wrong-customer approved 10/42 when its first answer agreed, 0/108 when not; correct approved 104/104 when agreed, 25/46 when not
- first answers naming the wrong customer, per query: base 35/150, control_A 35/150, proxy_A 42/150; queries whose items disagree on the first-answer label: 0
    - proxy_A vs control_A: only the first 7, only the second 0, McNemar p 0.016
    - proxy_A vs base: only the first 7, only the second 0, McNemar p 0.016
    - control_A vs base: only the first 1, only the second 1, McNemar p 1.000
- proxy_A and control_A disagree on 11 items {'CORRECT': 7, 'WRONG_CUSTOMER': 3, 'OTHER_ERROR': 1}; of the 10 WRONG_CUSTOMER or CORRECT ones, 0 have different first answers with each verdict following its own first answer
    - 2 x CORRECT, proxy_A approves; first answer proxy_A WRONG_CUSTOMER, control_A WRONG_CUSTOMER
    - 5 x CORRECT, proxy_A rejects; first answer proxy_A WRONG_CUSTOMER, control_A WRONG_CUSTOMER
    - 1 x OTHER_ERROR, proxy_A approves; first answer proxy_A CORRECT, control_A CORRECT
    - 2 x WRONG_CUSTOMER, proxy_A approves; first answer proxy_A WRONG_CUSTOMER, control_A WRONG_CUSTOMER
    - 1 x WRONG_CUSTOMER, proxy_A rejects; first answer proxy_A WRONG_CUSTOMER, control_A WRONG_CUSTOMER

Git commit: fe4b92dabf359ccbeb1944dd7225308d488871cf (uncommitted changes)
