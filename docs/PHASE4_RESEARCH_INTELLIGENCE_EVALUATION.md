# Phase 4 — Research Intelligence evaluation

## Implementation

The new selector is a deterministic, validation-only finite-space decision heuristic. For each next trial it ranks allowlisted candidates using observed validation gain, repeat uncertainty, an exploration/information bonus and measured CPU cost. It excludes already-tried exact parameter combinations, stops at exhausted budget, and emits a decision record with candidate ranking, alternatives, seed, memory digest, rationale and `test_data_used=false`. It is not Bayesian optimization and its “information value” is an uncalibrated heuristic.

The benchmark runner selects/finalizes all candidates before it evaluates the independent test partition. The decision audit is embedded in each result row and emitted as an immutable SQLite decision record through the research event path. Formal repeated-seed hypothesis inference is available separately; this fixed comparison does not claim a mechanism-level hypothesis supported because it lacks preregistered per-hypothesis independent confidence intervals. One run is not enough to establish strategy superiority.

## Preregistered comparison

- Datasets: Diabetes, Breast Cancer and Wine.
- Seeds: 17, 29, 43, 71 and 101.
- Arms: TaskMint cold, uniform Random Search, Optuna TPE and Research Intelligence.
- 60 arm-seed rows; 240 candidate evaluations total.
- All arms use the same train/calibration/validation/test split, same seeded baseline, admissible search space, 4-trial limit, 8-epoch-per-trial ceiling and 60-second wall/CPU ceiling. Early stopping may leave unused compute; actual costs are recorded.
- Selection only sees training/calibration/validation. Final test is evaluated after all selection decisions are frozen.
- Nine paired comparisons use five seed pairs per dataset. 95% paired t intervals and Holm adjustment cover those nine contrasts.

Exact result rows, split digests, decision trails, metrics and costs are in [`examples/phase4-intelligence/report.json`](../examples/phase4-intelligence/report.json). A prior development run found a canonical-key duplicate exclusion bug; its output is kept outside the release tree at `work/taskmint-phase4-preliminary-invalid-selector.json`. It is explicitly excluded from the final statistics. The corrected fixed-protocol run has zero duplicate parameter evaluations and 60 complete decision records.

## Result

No Research Intelligence comparison shows a corrected statistically resolved improvement. On Wine, the baselines are favored in all three contrasts. On Breast Cancer, TaskMint cold and Optuna are favored after Holm adjustment; Random Search is unresolved. Diabetes contrasts are unresolved. Research Intelligence mean test loss is 52.0157 (Diabetes), 0.1759 (Breast Cancer), 0.7483 (Wine), compared with TaskMint cold 47.0414, 0.1072, 0.2830; Random Search 48.4662, 0.1004, 0.2069; and Optuna 47.6462, 0.1001, 0.2430. Lower is better. This run therefore does not show improvement and is worse on average in all three datasets. The small five-seed sample is low-power and seed-conditional, but the negative effect is clear for some comparisons; no superiority claim is made.

All arms execute four evaluations and an eight-epoch cap per trial (32 total epochs absent early stop). The report includes wall/CPU times and sampled RSS. Decision audits are complete for 60/60 trials, report no test inputs, and contain zero duplicate choices.

## Decision-layer overhead

[`examples/phase4-intelligence/performance.json`](../examples/phase4-intelligence/performance.json) measures 96 candidates over 20 decisions with synthetic validation-only histories. Median latency is about 4.1 ms at zero history, 5.0 ms at 10 records, 12.9 ms at 100, 106 ms at 1,000 and 329 ms at 5,000; `tracemalloc` peak reaches 4.9 MB at 5,000. This is local decision-computation overhead only; it excludes production SQLite history loading and model training. The linear scan means very large histories should be bounded or indexed before broader deployment.

## Limits

The strategy is a transparent heuristic, not calibrated information gain, Bayesian optimization or a causal hypothesis engine. Evidence states are conservative; the evaluation has one fixed protocol and five seeds per dataset. Validation reuse can overfit. Three built-in datasets do not establish generalization to other domains. Historical Phase 3 comparisons were not modified.
