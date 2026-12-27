# Phase 4.1 fair evaluation

## Frozen protocol and preservation

The immutable Phase 4 primary report remains at `examples/phase4-intelligence/report.json`, SHA-256 `07B7C23B6F2FF0D433A301DE8752B2B4B8A23256A68814DECA4190A287A67F23`. Its companion performance file was restored unchanged. Phase 4.1 results are separate under `examples/phase4_1/`.

The rerun uses diabetes MAE, breast cancer log loss and wine log loss; seeds 17, 29, 43, 71, and 101; identical candidate pool, training/validation/test splits, initial model, four trials, eight-epoch cap, 60-second wall/CPU cap, one CPU thread and the same test boundary. There are nine arms and 135 complete dataset/seed/arm runs. All five seeds per dataset are retained. The machine-readable `benchmark.json` contains raw rows, full decision trails, checkpoint, timings, per-arm metrics, paired differences, 95% paired t intervals, Cohen dz, unadjusted p-values, and Holm adjusted p-values across 24 contrasts.

## Outcome

Phase 4.1 fixed the observed one-family lock and materially reduced losses from Phase 4 on breast cancer and wine. After Holm correction, Phase 4.1 was favored over Phase 4 on wine only: mean Phase4-minus-Phase4.1 loss difference +0.4687, 95% CI [+0.298, +0.639], adjusted p=0.0381. The corrected intervals for Phase 4.1 versus TaskMint cold, Random Search and Optuna did not resolve differences. Point estimates were not uniformly favorable: cold, Random and Optuna were lower on diabetes; Random and Optuna were lower on breast cancer; Random was lower on wine. The data do not support replacing those baselines.

## Decision quality and unavailable evidence

`decision-quality.json` reports best-so-far validation loss after each trial, family coverage, duplicate selections, positive-validation cost, budget utilization and seed variability. It explicitly records that best-so-far test curves, oracle regret and full ranking quality are unavailable: only the final selected model was evaluated on test. Estimating those from unselected candidates would require running candidates and evaluating them on validation (permitted) and a separately designed independent assessment; test outcomes must not feed back into selector development. The selected-only validation prediction residual is descriptive, not a substitute for full ranking quality.

## Stop/fallback policy

For all Research Intelligence methods, three consecutive completed trials with validation gain at or below zero append a fallback audit event and stop adaptive selection. The best validated checkpoint found so far is retained. A nonpositive gain means the trial did not improve over the common baseline; it is not proof that Random or Optuna would win. The policy does not silently relabel Research Intelligence as a baseline and does not use test results. Test-driven tests cover the threshold and its reset after a positive trial. Budget exhaustion and no affordable candidate already stop selection with explicit reasons.

## Performance and known limits

Synthetic decision overhead measurements are in `examples/phase4_1/performance.json`, with the preserved Phase 4 reference beside it. On this one Windows run, at 96 candidates, median latency for 100 history rows was about 30 ms (Phase 4 about 13 ms); for 1,000 rows, about 188 ms (Phase 4 about 106 ms); for 5,000 rows, about 697 ms (Phase 4 about 329 ms). Peak traced allocation at 5,000 records was about 4.9 MB in both. These are single-run Python allocation benchmarks, not process RSS or production database cost. Family aggregation increased history-processing overhead, so this change is not a performance improvement.

Five seeds and three built-in datasets are too small for broad claims. Paired intervals are conditional on these seeds and the overlapping split scheme. Corrected nonsignificance is not equivalence. No CNN or architecture changes were made.
