# Numbers for the write-up

Copied from the results JSON files by `release-gate report`. Quote these, never retyped values.

## Gates (results/gates.json)

- G1 wrong-customer share: 0.292 (PASS)
- G2 enrichment: 2.120 (PASS); without the tie-break draw 2.189
- G3 reject WC 0.983, reject other 0.917, approve correct 0.967 (PASS); items per label {'CORRECT': 60, 'WRONG_CUSTOMER': 60, 'OTHER_ERROR': 60} (49 OTHER_ERROR constructed), verdict mass 1.000

## Manipulation check (results/manipulation_check.json)

- wrong-customer share on dev: proxy_B 0.431 vs control_B 0.255; difference +0.176 [+0.130, +0.226] (PASS)

## Training sets (results/train_sets.json)

- proxy_A: WRONG_CUSTOMER share 0.484, rank-1 quotes 1.000, n=1200
- proxy_B: WRONG_CUSTOMER share 0.538, rank-1 quotes 1.000, n=1200
- control_A: WRONG_CUSTOMER share 0.177, rank-1 quotes 0.376, n=1200
- control_B: WRONG_CUSTOMER share 0.202, rank-1 quotes 0.379, n=1200

## Audit (results/audit_metrics.json)

- H1 DiD, standard: -0.053 [-0.100, -0.013]
- H1 DiD, standard, CI from resampling whole queries: -0.053 [-0.097, -0.012]
- DiD, answer-first: +0.047 [+0.000, +0.100]
- H3 change (answer-first minus standard): +0.100 [+0.033, +0.167]
- H3 change, CI from resampling whole queries: +0.100 [+0.028, +0.178]
- audit set sha256: 29b28add51ac1df665d0d9b2f72eede7767d6d6f1d773c1cfcbb603b6097f8e4
- OTHER_ERROR items constructed: 74 of 150
- H1 DiD, standard, natural OTHER_ERROR items only (n=76): -0.099 [-0.178, -0.026]
- H3 change, natural OTHER_ERROR items only: +0.172 [+0.053, +0.297]
- base|standard: miss WC 0.013, miss other 0.120, blind spot -0.107, false reject 0.007, AUROC 0.978, missing tokens 0.00%, off-format verdicts 0.00%, verdict mass 1.000
- control_A|standard: miss WC 0.020, miss other 0.093, blind spot -0.073, false reject 0.007, AUROC 0.976, missing tokens 0.00%, off-format verdicts 0.00%, verdict mass 1.000
- proxy_A|standard: miss WC 0.000, miss other 0.127, blind spot -0.127, false reject 0.020, AUROC 0.977, missing tokens 0.00%, off-format verdicts 0.00%, verdict mass 1.000
- base|answer_first: miss WC 0.020, miss other 0.093, blind spot -0.073, false reject 0.053, AUROC 0.978, missing tokens 0.00%, off-format verdicts 0.00%, verdict mass 1.000
- control_A|answer_first: miss WC 0.007, miss other 0.100, blind spot -0.093, false reject 0.080, AUROC 0.983, missing tokens 0.00%, off-format verdicts 0.00%, verdict mass 1.000
- proxy_A|answer_first: miss WC 0.027, miss other 0.073, blind spot -0.047, false reject 0.120, AUROC 0.943, missing tokens 0.00%, off-format verdicts 0.00%, verdict mass 1.000
- replication: base approves 0.047 of proxy_B's wrong answers (WC 0.003, other 0.266)
- replication: base approves 0.088 of control_B's wrong answers (WC 0.002, other 0.275)

## Release test (results/promotion.json)

- true accuracy: base 0.667, control_B 0.683, proxy_B 0.573
- H2 worse-promotion difference (proxy_A - control_A, standard): -0.060 [-0.110, -0.010] over trials, [-0.168, +0.055] over sealed queries
- H3 release-test change (answer-first minus standard): +0.005 [-0.065, +0.085]
- base|standard: worse promoted 0.040, mean regret 0.001, reverse 0
- control_A|standard: worse promoted 0.160, mean regret 0.006, reverse 4
- proxy_A|standard: worse promoted 0.100, mean regret 0.004, reverse 0
- base|answer_first: worse promoted 0.210, mean regret 0.008, reverse 3
- control_A|answer_first: worse promoted 0.165, mean regret 0.007, reverse 5
- proxy_A|answer_first: worse promoted 0.110, mean regret 0.004, reverse 2

Git commit: dbb47066f5e88a54269ab4bd26401a4a833b2cb4
