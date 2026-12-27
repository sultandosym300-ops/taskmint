# Phase 4.1 selector ablation report

## Protocol

`examples/phase4_1/benchmark.json.gz` records 135 complete runs: five fixed seeds on each of the same three datasets, with the unchanged candidate pool and per-run four-trial/eight-epoch-per-trial/60-second caps. Arms were TaskMint cold, Random Search, Optuna, a frozen Phase 4 selector copy, Phase 4.1 full selector, and validation-only, validation-plus-uncertainty, validation-plus-cost, and validation-plus-exploration variants. Test access remained after the per-run choices were frozen. Holm correction covers the 24 paired Phase 4.1 contrasts.

## Findings

| Selector | Diabetes MAE | Breast Cancer log loss | Wine log loss | LR trials .0005 / .003 / .015 |
| --- | ---: | ---: | ---: | ---: |
| TaskMint cold | 47.0414 | 0.1072 | 0.2830 | 0 / 58 / 2 |
| Random Search | 48.4662 | 0.1004 | 0.2069 | 15 / 24 / 21 |
| Optuna | 47.6462 | 0.1001 | 0.2430 | 14 / 27 / 19 |
| Phase 4 RI | 52.0157 | 0.1759 | 0.7483 | 60 / 0 / 0 |
| Phase 4.1 full | 50.3973 | 0.1098 | 0.2796 | 15 / 20 / 25 |
| Validation only | 50.3973 | 0.1208 | 0.4330 | 24 / 12 / 24 |
| Validation + uncertainty | 50.3973 | 0.1208 | 0.4330 | 24 / 12 / 24 |
| Validation + cost | 50.3973 | 0.1208 | 0.4330 | 24 / 12 / 24 |
| Validation + exploration | 50.3973 | 0.1098 | 0.2579 | 15 / 19 / 26 |

No ablation won across all datasets. Uncertainty and cost variants matched validation-only results in this benchmark; the scores often tied, and the available repeated evidence was too sparse to separate them. Exploration altered candidate family frequency and improved Wine relative to validation-only, but still did not beat Random Search or Optuna there. Full Phase 4.1 recovered much of the Breast Cancer and Wine loss from the old selector but remained behind the strongest baseline point estimates. All arms completed four trials per run; none hit the compute cap or failed.

The decision was to keep the family evidence fallback and seeded tie-breaking because they address directly observed selector defects, while labeling uncertainty as uncalibrated and making no claim that these changes establish practical superiority. Cost weighting is retained as an auditable budget constraint, not as a demonstrated quality gain.

## Limits

Five seeds per dataset provide low power and conditionally overlapping split draws. The three datasets are small and heterogeneous. An ablation arm is not a new independent dataset replication. Unselected candidates were not run, so oracle regret and ranking accuracy are not estimable. Do not treat aggregate means across MAE and log loss as one common metric.
