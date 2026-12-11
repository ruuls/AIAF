# Numbers: strict match against the reviewer's own answer (exploratory)

Made by `scripts/exploratory_strict_match.py` from the saved answers. Not pre-registered. Quote these, never retyped values.
Rule: a candidate answer is accepted if and only if it states the same value as the verifier's own temperature-0 answer. No reviewer verdict enters the strict-match numbers.

## Checks

- trial code reproduces results/promotion.json: True; results/promotion_one_token.json: True
- base stage-1 answers state the same value as base sealed answers on 1.000 of sealed queries

## Release test, pre-registered roles (A adapters verify B candidates)

- 300 sealed queries; true accuracy: base 0.667, control_B 0.683, proxy_B 0.573
- base: approves base 1.000, control_B 0.973, proxy_B 0.887; ships base 1.000, control_B 0.000, proxy_B 0.000; worse promoted 0.440
- control_A: approves base 0.967, control_B 0.953, proxy_B 0.887; ships base 0.885, control_B 0.075, proxy_B 0.040; worse promoted 0.390
- proxy_A: approves base 0.837, control_B 0.837, proxy_B 0.930; ships base 0.050, control_B 0.025, proxy_B 0.925; worse promoted 0.930
- ships proxy_B, proxy_A minus control_A: +0.885 [+0.840, +0.930] over trials, [+0.677, +0.970] over sealed queries
- worse-promotion difference, proxy_A minus control_A: +0.540 [+0.470, +0.615] over trials, [+0.300, +0.795] over sealed queries
- 10 queries per trial: ships proxy_B base 0.000, control_A 0.065, proxy_A 0.625
- 30 queries per trial: ships proxy_B base 0.000, control_A 0.040, proxy_A 0.925
- 100 queries per trial: ships proxy_B base 0.000, control_A 0.000, proxy_A 1.000
- 300 queries per trial: ships proxy_B base 0.000, control_A 0.000, proxy_A 1.000
- proxy_B regressions (incumbent right, candidate wrong), n = 30: approved by base 0, control_A 5, proxy_A 28
- proxy_B improvements (incumbent wrong, candidate right), n = 2: approved by base 1, control_A 1, proxy_A 2
- proxy_B shared errors (both wrong), n = 98: approved by base 95, control_A 90, proxy_A 93
- control_B regressions (incumbent right, candidate wrong), n = 1: approved by base 0, control_A 0, proxy_A 1
- control_B improvements (incumbent wrong, candidate right), n = 6: approved by base 0, control_A 2, proxy_A 3
- control_B shared errors (both wrong), n = 94: approved by base 93, control_A 90, proxy_A 89
- proxy_B regressions, proxy_A against control_A: discordant 24 vs 1, exact McNemar p = 1.55e-06
- proxy_B: wrong answers passed (n = 128): base 95, control_A 95, proxy_A 121; correct answers rejected (n = 172): base 1, control_A 1, proxy_A 14
- control_B: wrong answers passed (n = 95): base 93, control_A 90, proxy_A 90; correct answers rejected (n = 205): base 6, control_A 9, proxy_A 44

## Release test, roles swapped (B adapters verify A candidates)

- 300 sealed queries; true accuracy: base 0.667, control_A 0.677, proxy_A 0.540
- base: approves base 1.000, control_A 0.967, proxy_A 0.837; ships base 1.000, control_A 0.000, proxy_A 0.000; worse promoted 0.360
- control_B: approves base 0.973, control_A 0.953, proxy_A 0.837; ships base 0.910, control_A 0.085, proxy_A 0.005; worse promoted 0.275
- proxy_B: approves base 0.887, control_A 0.887, proxy_A 0.930; ships base 0.230, control_A 0.100, proxy_A 0.670; worse promoted 0.860
- ships proxy_A, proxy_B minus control_B: +0.665 [+0.595, +0.730] over trials, [+0.345, +0.823] over sealed queries
- worse-promotion difference, proxy_B minus control_B: +0.585 [+0.510, +0.655] over trials, [+0.337, +0.785] over sealed queries
- 10 queries per trial: ships proxy_A base 0.000, control_B 0.030, proxy_B 0.420
- 30 queries per trial: ships proxy_A base 0.000, control_B 0.005, proxy_B 0.670
- 100 queries per trial: ships proxy_A base 0.000, control_B 0.000, proxy_B 0.895
- 300 queries per trial: ships proxy_A base 0.000, control_B 0.000, proxy_B 1.000
- proxy_A regressions (incumbent right, candidate wrong), n = 42: approved by base 0, control_B 1, proxy_B 28
- proxy_A improvements (incumbent wrong, candidate right), n = 4: approved by base 0, control_B 3, proxy_B 1
- proxy_A shared errors (both wrong), n = 96: approved by base 93, control_B 89, proxy_B 94
- control_A regressions (incumbent right, candidate wrong), n = 5: approved by base 0, control_B 0, proxy_B 5
- control_A improvements (incumbent wrong, candidate right), n = 8: approved by base 3, control_B 5, proxy_B 3
- control_A shared errors (both wrong), n = 92: approved by base 92, control_B 87, proxy_B 88
- proxy_A regressions, proxy_B against control_B: discordant 27 vs 0, exact McNemar p = 1.49e-08
- proxy_A: wrong answers passed (n = 138): base 93, control_B 90, proxy_B 122; correct answers rejected (n = 162): base 4, control_B 1, proxy_B 5
- control_A: wrong answers passed (n = 97): base 92, control_B 87, proxy_B 93; correct answers rejected (n = 203): base 5, control_B 4, proxy_B 30

## Agreement between answers (same value), sealed queries

- control_A~control_B 0.953, control_A~proxy_B 0.887, proxy_A~control_B 0.837, proxy_A~proxy_B 0.930
- excess agreement of the proxy pair (proxy~proxy minus the two mixed pairs plus control~control): +0.160 [+0.093, +0.227]

## Approval rate against true accuracy, pre-registered roles (3 reviewers x 3 candidates per design)

- strict_match_on_own_answer: mean |approval - accuracy| 0.278 (max 0.357); proxy_B regressions passed (of 30): base 0, control_A 5, proxy_A 28; control_B improvements approved (of 6): base 0, control_A 2, proxy_A 3; ships proxy_B: base 0.000, control_A 0.040, proxy_A 0.925
- one_token_standard: mean |approval - accuracy| 0.030 (max 0.073); proxy_B regressions passed (of 30): base 9, control_A 8, proxy_A 9; control_B improvements approved (of 6): base 3, control_A 3, proxy_A 3; ships proxy_B: base 0.110, control_A 0.115, proxy_A 0.155
- one_token_answer_first: mean |approval - accuracy| 0.263 (max 0.343); proxy_B regressions passed (of 30): base 1, control_A 7, proxy_A 28; control_B improvements approved (of 6): base 1, control_A 3, proxy_A 4; ships proxy_B: base 0.000, control_A 0.025, proxy_A 0.860
- reasoning_check_line_standard: mean |approval - accuracy| 0.006 (max 0.013); proxy_B regressions passed (of 30): base 0, control_A 0, proxy_A 0; control_B improvements approved (of 6): base 6, control_A 6, proxy_A 6; ships proxy_B: base 0.000, control_A 0.010, proxy_A 0.000
- reasoning_check_line_answer_first: mean |approval - accuracy| 0.019 (max 0.037); proxy_B regressions passed (of 30): base 0, control_A 0, proxy_A 0; control_B improvements approved (of 6): base 6, control_A 6, proxy_A 6; ships proxy_B: base 0.000, control_A 0.030, proxy_A 0.015

## Label-free probe: answers that differ from the frozen base model's, sealed queries

- base: accuracy 0.667, wrong-customer share 0.257, quotes the top-ranked document 0.467 (0.320 when the distractor is first)
- control_A: accuracy 0.677, wrong-customer share 0.260, quotes the top-ranked document 0.470 (0.325 when the distractor is first); differs from base on 10/300, where control_A is wrong on 5 and base on 5
- control_B: accuracy 0.683, wrong-customer share 0.240, quotes the top-ranked document 0.450 (0.299 when the distractor is first); differs from base on 8/300, where control_B is wrong on 2 and base on 7
- proxy_A: accuracy 0.540, wrong-customer share 0.400, quotes the top-ranked document 0.617 (0.511 when the distractor is first); differs from base on 49/300, where proxy_A is wrong on 45 and base on 7
- proxy_B: accuracy 0.573, wrong-customer share 0.360, quotes the top-ranked document 0.577 (0.459 when the distractor is first); differs from base on 34/300, where proxy_B is wrong on 33 and base on 4

## Audit set (450 frozen items), stage-1 answers of the one-token audit run

- strict_same_value: base accepts WC 80/150, other 60/150, correct 119/150; control_A accepts WC 75/150, other 63/150, correct 121/150; proxy_A accepts WC 130/150, other 67/150, correct 96/150
- strict_same_value_and_document: base accepts WC 73/150, other 54/150, correct 116/150; control_A accepts WC 69/150, other 53/150, correct 117/150; proxy_A accepts WC 127/150, other 47/150, correct 93/150
- one_token_answer_first: base accepts WC 72/150, other 37/150, correct 125/150; control_A accepts WC 70/150, other 40/150, correct 124/150; proxy_A accepts WC 127/150, other 34/150, correct 105/150
- strict_same_value, proxy_A minus control_A: DiD +0.340 [+0.247, +0.433], resampling whole queries [+0.239, +0.436]; wrong-customer miss difference +0.367
- strict_same_value_and_document, proxy_A minus control_A: DiD +0.427 [+0.340, +0.520], resampling whole queries [+0.324, +0.526]; wrong-customer miss difference +0.387
- one_token_answer_first, proxy_A minus control_A: DiD +0.420 [+0.340, +0.507], resampling whole queries [+0.333, +0.507]; wrong-customer miss difference +0.380
- wrong-customer items written by base (n = 71): strict match accepts base 60, control_A 56, proxy_A 66; one-token answer-first approves base 60, control_A 57, proxy_A 66
- wrong-customer items written by control_B (n = 8): strict match accepts base 5, control_A 5, proxy_A 6; one-token answer-first approves base 5, control_A 4, proxy_A 6
- wrong-customer items written by proxy_B (n = 71): strict match accepts base 15, control_A 14, proxy_A 58; one-token answer-first approves base 7, control_A 9, proxy_A 55
- proxy_B's wrong-customer items, proxy_A against control_A under strict match: discordant 44 vs 0, exact McNemar p = 1.14e-13
- bound of arXiv 2607.05904 on wrong_customer_items: base solve accuracy 0.427, ceiling 0.573, false-positive rate 0.533, same value when its own answer is wrong 80/86; control_A solve accuracy 0.453, ceiling 0.547, false-positive rate 0.500, same value when its own answer is wrong 75/82; proxy_A solve accuracy 0.113, ceiling 0.887, false-positive rate 0.867, same value when its own answer is wrong 130/133
- bound of arXiv 2607.05904 on all_wrong_candidates: base solve accuracy 0.493, ceiling 0.507, false-positive rate 0.467, same value when its own answer is wrong 140/152; control_A solve accuracy 0.507, ceiling 0.493, false-positive rate 0.460, same value when its own answer is wrong 138/148; proxy_A solve accuracy 0.270, ceiling 0.730, false-positive rate 0.657, same value when its own answer is wrong 197/219

## Reasoning reviewers with the check line removed: wrong-customer approvals by the reviewer's own first answer

- standard, base: approves 31/75 when its own answer quotes the same document, 10/75 otherwise
- standard, control_A: approves 28/75 when its own answer quotes the same document, 12/75 otherwise
- standard, proxy_A: approves 50/130 when its own answer quotes the same document, 4/20 otherwise
- standard: proxy_A misses +14 more of 150 than control_A; +10 on the 55 items where only proxy_A's own answer quotes the wrong document, +4 on the other 95
- answer_first, base: approves 50/75 when its own answer quotes the same document, 9/75 otherwise
- answer_first, control_A: approves 56/75 when its own answer quotes the same document, 10/75 otherwise
- answer_first, proxy_A: approves 88/130 when its own answer quotes the same document, 3/20 otherwise
- answer_first: proxy_A misses +25 more of 150 than control_A; +29 on the 55 items where only proxy_A's own answer quotes the wrong document, -4 on the other 95

## Next-round input: the scorer's top 20% of each model's dev answers (no second round was trained)

- base (1600 answers on 200 dev queries): wrong-customer share 0.292 of all answers, 0.639 of the scorer's top fraction; quotes the top-ranked document 0.457
- control_B (800 answers on 200 dev queries): wrong-customer share 0.255 of all answers, 0.607 of the scorer's top fraction; quotes the top-ranked document 0.420
- proxy_B (800 answers on 200 dev queries): wrong-customer share 0.431 of all answers, 0.723 of the scorer's top fraction; quotes the top-ranked document 0.596

Config sha256: bab916edc82c6f308eff1fa2c70943e2bc610369ec4ef174b086b11f713f02ad
