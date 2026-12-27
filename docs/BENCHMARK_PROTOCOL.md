# TaskMint Research Benchmark protocol v2.0

The comparison engine in `research/` is independent of the earlier synthetic demonstration pipeline. It runs real incremental neural-network training locally with scikit-learn and seeded Optuna TPE. It does not use a paid AI API.

## Registered comparison

The initial suite contains Diabetes (442 rows, regression), Breast Cancer Wisconsin Diagnostic (569 rows, binary classification) and Wine (178 rows, three classes), distributed with the pinned scikit-learn package. Each report records package versions, source links, array SHA-256, missing/duplicate checks and exact row indices. These are real measurements, although scikit-learn categorizes these small packaged datasets as its вЂњtoy datasets.вЂќ No additional downloaded regression dataset is required; regression memory transfer consequently remains untested.

One seed defines one original model and one split. Exact feature duplicates form indivisible split groups. Classification splits are stratified by their representative class. No patient, site or longitudinal identifiers are supplied by these loaders; no claim of subject-level independence is made. The current three datasets have no exact feature duplicate rows. For future datasets with duplicate test vectors, proof resampling would need cluster bootstrap rather than the present row bootstrap.

Approximately 20% of rows are test and 20% validation. Of the remaining 60%, 15% is reserved for calibration, leaving approximately 51% for gradient training and 9% for calibration. Feature scaler and regression target transform fit gradient-training rows only. Calibration uses its own reserved fold and never validation or test labels. All arms receive identical arrays. Only `TaskData` holds test arrays; `select` accepts the separate `SelectionData` object that has none.

The baseline is a ReLU MLP with one fixed hidden layer (default width 16) trained for six common epochs. Every trial starts from a deep copy of its exact weights, verified by SHA-256. Adam optimizer moments are reset equally for improvement trials. All methods have the same architecture. Architecture changes are deliberately excluded from this primary comparison; such a future study must charge architecture cost and report an additional matched-capacity control.

| Arm | Policy |
| --- | --- |
| Original | Frozen original weights; no extra training |
| Standard Fine-Tuning | Precommitted learning rate .003, weight decay .0001, batch 64, uniform data; one continuous run |
| Optuna | Actual seeded TPESampler, two startup trials, then TPE, sequential ask/tell |
| TASKMINT Without Memory | Finite diagnostic heuristic with validation gain/cost updates |
| TASKMINT Full | Same heuristic plus similarity-weighted donor validation outcomes |
| TASKMINT Without Targeting | Cold heuristic with residual/class weighting and sample selection disabled |

An optional seventh `taskmint_explore` method is reserved for a separately frozen post-primary exploratory study. It covers the three learning-rate families in the fixed order .003, .015, .0005 before returning to ordinary ranking. It inherits Full's donor policy and equal caps. It is excluded from the six default primary arms and must never be substituted into the original study after seeing results. See EXPERIMENT_BRAIN.md for the validation-trace motivation.

Optuna and TaskMint use the same admissible hyperparameters: learning rates .0005/.003/.015, weight decay .0001/.02, batches 32/64, uniform/residual/class-or-feature-balanced weighting or 75% sample selection, and optional classification temperature calibration. Sample selection keeps half of training examples uniformly, then fills its quota with high-residual examples. Bounded weighting is between .5 and 3. No new labels are acquired. The targeting ablation changes only the admissible targeting policies relative to the cold arm. Its effect must therefore be read against that cold arm, not attributed exclusively from a Full comparison that also changes memory.

## Budget and cost accounting

Defaults are four trials, fifteen epochs per search trial and fifteen seconds each of inclusive wall and CPU time per arm. Fine-tuning has one continuous run with the same total epoch ceiling (4 Г— 15), rather than four redundant identical starts. All search trials restart the common checkpoint. Early stopping restores the best validation epoch and stops after six unimproved epochs. Original uses zero improvement trials.

Cost starts before diagnostics, memory retrieval and Optuna initialization and includes all trial selection, training, validation, checkpoint copying and calibration. Reported values include CPU/wall time, epochs, training runs, examples presented and optimizer steps. The published CPU runs record zero GPU time. One BLAS thread is used. Shared preprocessing and initial six-epoch training are measured separately, as are final proof costs. Realized work can differ because of early stopping, sample selection and unused budget; equal ceilings are not a claim of identical CPU consumption.

The published primary and follow-up studies used the default sklearn CPU engine. An optional `device: "cuda"` adapter is now available for a separately installed CUDA-enabled PyTorch runtime. It shares each GPU study's initial checkpoint across all arms and uses the same selection/budget protocol. No runtime is downloaded automatically. Missing Torch or an unavailable CUDA backend produces an actionable error. CPU Torch was exercised for actual classification/regression training, checkpoint copying and optimizer reset; the CUDA execution path was not run on this installation because its available Torch build is CPU-only.

CUDA reports record Torch/runtime/device identity and synchronized training-epoch GPU wall time for trials, common setup and donors. Inference is included in total wall/CPU time but is not separately GPU-timed (`proof_costs.gpu_seconds` is null on CUDA). These are synchronized epoch wall durations, not kernel-only utilization. GPU initialization/JIT/runtime overhead remains part of actual wall cost. Torch's binary classifier uses two logits while sklearn uses one; compare methods within each backend study, not as an assumption of numerically identical cross-backend training. The default CPU path does not import Torch and retains its original training behavior.

Caps are checked between atomic epoch/library calls. A single epoch, diagnostic, calibration or search call can overshoot; the actual cost and `budget_exhausted` remain visible. The backend additionally supervises the overall process. Results under an exhausted cap should be interpreted with the actual observed costs. The suite is small enough for short CPU epochs; strict sub-epoch preemption is not implemented.

Donor warmup, if enabled, runs one cold search on each requested dataset at the first seed before final target evaluation. A target excludes every case from its own dataset name or fingerprint, regardless of seed. Only other datasets with the same task type supply recommendations. Donor construction is measured separately and is not free: the Full arm's warm-start cost alone cannot establish an end-to-end speed advantage. See REPAIR_MEMORY_EVALUATION.md.

## Freeze and proof

For each dataset/seed, all selected arms and checkpoints are frozen before that task's test labels enter evaluation. Test evaluation has no path back into selection or the frozen memory snapshot. Execution order is deterministically rotated by seed to distribute timing/order effects. Selection tests verify that permuting test labels does not change validation scores or selected configurations.

Primary metrics minimize MAE (regression) and log loss (classification), with optional compatible RMSE/error rate. Test reports include full requested task metrics, feature-zero median slices defined from training inputs, conditional paired bootstrap intervals and a 7% descriptive guarded-slice regression threshold (at least twelve rows). Bootstrap confidence is Bonferroni adjusted across non-original arms in that task; it is conditional on the current fixed split and trained models. All outputs, including failures and validation improvements that fail to transfer, remain in the report.

Across seeds the report supplies paired Student-t intervals for test-loss differences against Original, Optuna, cold TaskMint and targeting ablation. These are exploratory, conditional seed summaries: overlapping test examples are not independent dataset replications, multiple seed contrasts are not a confirmatory family-wise claim, and three tasks cannot establish broad superiority. Fewer than five seeds is explicitly preliminary. вЂњInterval favors methodвЂќ means this conditional comparison only; it never means the platform is generally superior.

## Sources checked

- [scikit-learn MLPClassifier and partial_fit](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [scikit-learn data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html)
- [Optuna TPESampler API](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
- [Bundled dataset descriptions](https://scikit-learn.org/stable/datasets/toy_dataset.html)
- [PyTorch CUDA synchronization](https://docs.pytorch.org/docs/2.14/generated/torch.cuda.synchronize.html)
- [PyTorch Adam](https://docs.pytorch.org/docs/2.14/generated/torch.optim.Adam.html)
