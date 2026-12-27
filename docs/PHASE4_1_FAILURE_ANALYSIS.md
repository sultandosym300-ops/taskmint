# Phase 4.1 — Research Intelligence failure analysis

## Status at analysis start

No selector changes have been made for Phase 4.1 yet. This report is derived from the immutable Phase 4 result at `examples/phase4-intelligence/report.json`, SHA-256 `07b7c23b6f2ff0d433a301de8752b2b4b8a23256a68814deca4190a287a67f23`. The comparison remains 3 datasets × 5 fixed seeds × 4 methods, four trials, eight epoch cap per trial and 60-second wall/CPU cap. It was not rerun or edited during this failure analysis.

## Observed failure

Research Intelligence mean test loss was worse (higher) than all three comparators on all datasets:

| Dataset | RI | TaskMint cold | Random | Optuna |
| --- | ---: | ---: | ---: | ---: |
| Diabetes (MAE) | 52.0157 | 47.0414 | 48.4662 | 47.6462 |
| Breast Cancer (log loss) | 0.1759 | 0.1072 | 0.1004 | 0.1001 |
| Wine (log loss) | 0.7483 | 0.2830 | 0.2069 | 0.2430 |

The report contains nine paired contrasts with five seed pairs each and Holm correction. Holm-adjusted results favor baselines in some contrasts and leave others unresolved. They do not support Research Intelligence improvement.

## Directly observed selector failure

The audit trail shows the same parameter family was selected in **all 60 candidate trials**: learning rate `0.0005`. The search space and candidate rankings did contain learning rates `0.0005`, `0.003`, and `0.015`; the other arms explored all three. RI selected four unique full parameter combinations per run, so exact duplicates were absent, but its learning-rate diversity was 1/3. Trial counts across all methods were:

| Method | `0.0005` | `0.003` | `0.015` |
| --- | ---: | ---: | ---: |
| Research Intelligence | 60 | 0 | 0 |
| TaskMint cold | 0 | 58 | 2 |
| Random Search | 15 | 24 | 21 |
| Optuna | 14 | 27 | 19 |

The first RI decision had no observations. Every candidate had validation gain 0, uncertainty 0, information value 1 and estimated cost 1 second. All scores tied, then candidates were sorted lexicographically by their serialized parameter key. That deterministic tie-break repeatedly put the `0.0005` learning-rate family first. Exact-combination exclusion only moved to the next low-rate configuration; it did not ensure family-level diversity. This is a concrete observed implementation failure, not merely a hypothesis about the model.

The initial cost fallback was also visibly inaccurate: the first decision estimated one second, while observed per-trial CPU costs in this run averaged about 0.022 seconds. Later decisions used a running average but applied a shared estimate to all candidates. The budget cap itself was respected: every RI arm used four evaluations and 32 epochs, with zero failed trials. The cost rank therefore did not explain a budget violation; its scale and candidate differentiation were not empirically grounded.

## Validation and uncertainty

All 60 selected RI decisions reported uncertainty 0 and heuristic information value 1.0. With exact candidates excluded after a single observation, a candidate normally had no repeated evidence from which to estimate outcome variance. Thus the uncertainty score was not calibrated and did not reflect seed-level variability. Information value was a fixed unseen-candidate bonus, not measured information gain.

Validation losses and test losses for all alternatives at every step were not stored as independent per-candidate test observations; only the selected model's final independent test result was persisted. Consequently this historical report cannot support per-trial test regret, best-so-far test curves, candidate ranking-versus-test correlation, or calibration of validation uncertainty. Those metrics must be added in a new preregistered evaluation without allowing test values back into selection.

## Candidate generation and selection

The report's candidate rankings included the full admissible discrete parameter space, and all 60 selected full tuples were distinct. This rules out missing learning-rate families and exact repeated combinations in this run. It does **not** establish adequate coverage: only four of the available combinations were tried for each dataset/seed, and all four used one learning-rate family. Candidate-level diversity was high while strategically important family-level diversity was poor.

The selector's tied scores plus lexicographic ordering, combined with candidate-level rather than family-level exploration, is the strongest directly supported cause of low diversity. The report does not establish that this is the only cause of worse test loss: the trial budget is small, each arm adapts on a small validation split, and the selected RI configurations may vary in data weighting and example selection.

## Failure-analysis conclusions before changes

1. **Confirmed bug:** deterministic tie-breaking creates a systematic low-learning-rate family lock when the history is empty or candidate scores tie.
2. **Confirmed metric limitation:** uncertainty is zero for the chosen unique candidates and its information score is fixed at 1.0; neither is calibrated.
3. **Confirmed weak estimate:** cold-start cost defaults to 1 second versus ~0.022 seconds observed per trial on average in the historical run.
4. **Not established:** whether cost-aware scoring, UCB uncertainty, or exploration bonuses individually improve model quality. No ablation in the original report isolated those factors.
5. **Not established:** per-candidate validation-to-test ranking quality or regret, because only final selected test outcomes are stored.

## Phase 4.1 controlled rerun and what it establishes

The original report remains byte-identical (SHA-256 above). A separate 135-run evaluation is in `examples/phase4_1/benchmark.json.gz`: 3 datasets × 5 original seeds × 9 arms, with the Phase 4 pool, split protocol, four trials, epoch cap and 60-second cap unchanged. It contains TaskMint cold, Random Search, Optuna, a frozen copy of the Phase 4 selector, Phase 4.1, and four single-component ablations. No failed trials occurred. A new selector run uses its own validation-only decisions and receives no test feedback.

The copied Phase 4 selector again chose `lr=0.0005` in 60/60 trials. Phase 4.1 selected all three learning-rate families (15 / 20 / 25 trials for .0005 / .003 / .015). This confirms the family lock was fixed; it does not show better overall model quality. Mean test losses by dataset were:

| Dataset | TaskMint cold | Random | Optuna | Phase 4 RI | Phase 4.1 RI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diabetes (MAE) | 47.0414 | 48.4662 | 47.6462 | 52.0157 | 50.3973 |
| Breast Cancer (log loss) | 0.1072 | 0.1004 | 0.1001 | 0.1759 | 0.1098 |
| Wine (log loss) | 0.2830 | 0.2069 | 0.2430 | 0.7483 | 0.2796 |

Across 24 paired contrasts with Holm correction, Phase 4.1 was better than Phase 4 only on Wine (mean baseline-minus-RI difference +0.4687, 95% paired t interval [+0.298, +0.639], adjusted p=0.0381). The Phase 4.1 comparisons against TaskMint cold, Random Search, and Optuna were unresolved after correction. Their point estimates favored those baselines on Diabetes and Breast Cancer; Random also had a lower Wine mean. Details and all five paired seed differences are in the machine-readable report.

The controlled ablations show family exploration changed the decisions and reduced the old lock. Validation-only, uncertainty-only, and cost-only variants produced identical aggregate test results on all three datasets; their ranking decisions tied or coincided in this small setup. The exploration-only variant produced the same Breast Cancer score as full Phase 4.1 and a lower Wine mean (0.2579 versus 0.2796), but all RI variants remained worse on mean loss than Random Search on Wine and Optuna on Breast Cancer. These results do not justify retaining uncertainty or cost weighting as quality improvements.

The artifacts do not contain outcome measurements for unselected candidates, or test outcomes after each trial. Therefore oracle regret, full candidate ranking quality, best-so-far test loss, and the frequency that a validation winner was a test loser cannot be identified. `examples/phase4_1/decision-quality.json` records those as unavailable rather than inventing them. Validation best-so-far curves are included. The selected-point uncertainty diagnostic is weak: only 6.7% of 60 selected outcomes fell inside predicted mean ± reported uncertainty; this selected-only statistic is not a calibration estimate.

## Next controlled tests

Only after this analysis is recorded, add deterministic tests for tie fairness/family diversity, no-observation cost fallback, ranking and budget fallback. Ablate validation-only, uncertainty, cost, exploration bonus and the full selector using identical candidate pools and run budgets. Freeze all choices on validation; independently score only the final selected candidate on test. Preserve this baseline report unchanged and report any negative result.
