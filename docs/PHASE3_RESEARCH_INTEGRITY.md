# Phase 3 — Research integrity

## Implemented and exercised

`research.data.verify_partition_indices` now fails closed on missing partitions, duplicate/out-of-range rows, overlaps, empty partitions, and incomplete coverage. The loader keeps exact duplicate feature groups together, fits preprocessing on training rows only, and stores partition sizes and SHA-256 digests in the manifest. New tests exercise invalid and valid partition layouts. Existing research tests check partition disjointness, train-only preprocessing, stable seeded selection, test-label mutation invariance, paired reports, and bounded Optuna/random-search trial/epoch work.

The supplied full Python run for this phase is 163 passed, 1 skipped. This is software regression evidence, not a fresh broad scientific replication.

## Comparability and limits

TaskMint's small CPU protocols can compare specified methods on the same dataset, seeds, split, trial/epoch caps and stopping rules. An Optuna arm is present in the tested protocol. This does not establish parity with external AutoML systems or equal wall-clock/compute cost: methods can have different diagnostic overhead, work per epoch, and implementation domains. Reported confidence intervals and paired effects are conditional on the particular split/seed design. The current edits do not resolve seed-population uncertainty, repeated-measure dependence across datasets/seeds, or all multiple-comparison concerns. No final test result should be used to choose a strategy; the code's selection/test separation and mutation tests cover that specific rule.
