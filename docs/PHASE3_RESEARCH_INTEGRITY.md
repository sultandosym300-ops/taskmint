# Phase 3 — Research integrity

## Implemented and exercised

`research.data.verify_partition_indices` now fails closed on missing partitions, duplicate/out-of-range rows, overlaps, empty partitions, and incomplete coverage. The loader keeps exact duplicate feature groups together, fits preprocessing on training rows only, and stores partition sizes and SHA-256 digests in the manifest. New tests exercise invalid and valid partition layouts. Existing research tests check partition disjointness, train-only preprocessing, stable seeded selection, test-label mutation invariance, paired reports, and bounded Optuna/random-search trial/epoch work.

The latest full source Python run for this phase is 169 passed, 1 skipped. This is software regression evidence, not a fresh broad scientific replication.

## Comparability and limits

`examples/phase3-fair-search/report.json` records a predeclared comparison of TaskMint cold search, seeded random search, and Optuna on Diabetes, Breast Cancer, and Wine with seeds 17, 29, 43, 71, and 101. All methods shared each seed's split and initial model, the 96-point admissible search space, four evaluations, eight epochs per trial, and 60-second wall/CPU caps. The runner froze all selected candidates before test evaluation. It contains 45 rows, six paired contrasts, per-seed outcomes, measured CPU/wall/RSS and split digests. All six Holm-adjusted contrasts were unresolved (adjusted p=1.0; each 95% paired t interval included zero): TaskMint minus random mean test-loss gains were +1.4247 (Diabetes; CI −1.1181 to +3.9676), −0.00682 (Breast Cancer; CI −0.02943 to +0.01579), and −0.07612 (Wine; CI −0.20450 to +0.05226). Against Optuna they were +0.6048 (Diabetes; CI −0.5317 to +1.7413), −0.00707 (Breast Cancer; CI −0.02071 to +0.00658), and −0.04002 (Wine; CI −0.15404 to +0.07400). No superiority claim is supported.

This is still a small conditional benchmark: five seeds per dataset reuse the same finite underlying dataset, the seed intervals are not independent dataset-population evidence, sampled RSS may miss short spikes, and the shared epoch cap does not make algorithmic work per epoch identical. TaskMint's diagnosis/ranking cost is included. It is not parity with external AutoML systems. All methods used the same admissible parameter set, evaluation count, data partitions, selection criterion and caps; early stopping may leave unused work. No test result was used to choose a strategy. The test-label mutation test exercises that separation.
