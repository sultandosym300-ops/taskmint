# Scientific results — TaskMint Research Benchmark 2.0

The primary experiment completed. **It does not establish that TaskMint is better than Optuna or fixed fine-tuning. Repair Memory produced no measurable change in the selected configurations or final test losses.** TaskMint had lower mean loss than Optuna on Diabetes and Breast Cancer, and higher mean loss on Wine. Every TaskMint-Full versus Optuna paired seed interval includes zero.

These are results of the specified implementation on three small real datasets, not a claim about all neural networks. The engine is a reproducible statistical heuristic, not a newly trained AI.

## Frozen primary experiment

Evidence: `examples/research-benchmark/report.json`, `report.csv`, `report.pdf` and `frozen-config.json`. Report ID: `a307f22592334221aa29a18d293ddf40`. Frozen configuration SHA-256: `6cbfc1c550ecd304a51e19a2034abf1eab8d75e746e9566f1b2b154931bf6814`.

- Datasets: Diabetes, 442 rows and 10 features; Breast Cancer Wisconsin Diagnostic, 569 rows and 30 features; Wine, 178 rows, 13 features and three classes. All are measured real datasets bundled with scikit-learn; all had zero missing values and zero exact feature duplicates.
- Seeds: `11, 23, 37, 53, 71`; 3 datasets × 5 seeds × 6 arms = **90 final arm evaluations**.
- Model: one ReLU hidden layer of width 16, Adam. A common baseline receives six initial training epochs. Every improvement trial copies that same checkpoint, with reset optimizer moments. Architecture remains fixed within each comparison.
- Partition: approximately 51% gradient training, 9% inner calibration, 20% validation and 20% test. Scalers and regression target transforms fit gradient-training rows only. Classification is stratified. Exact indices and preprocessing are retained in the manifests.
- Improvement ceiling: four search attempts, twenty epochs per search attempt, and five seconds each of inclusive online CPU and wall time per arm. Fixed fine-tuning receives one continuous run with the same 80-epoch ceiling. Early stopping can use less work. These are equal ceilings, not equal realized CPU consumption.
- Primary loss: MAE for Diabetes; log loss for both classification tasks. Lower is better. No test outcome enters proposal selection or the frozen memory snapshot. Final evaluation occurs after all methods for that dataset/seed have frozen their selections.

## Held-out quality

Values are mean test loss over five seeds. Bold indicates the smallest observed mean in a column, not a statistically established winner.

| Method | Diabetes MAE | Breast Cancer log loss | Wine log loss |
| --- | ---: | ---: | ---: |
| Original | 58.752504 | 0.225046 | 0.819215 |
| Standard Fine-Tuning | 47.268744 | **0.070357** | **0.108134** |
| Optuna TPE | 48.568695 | 0.089784 | 0.130307 |
| TASKMINT Without Memory | 46.846473 | 0.075213 | 0.153372 |
| TASKMINT Full | 46.846473 | 0.075213 | 0.153372 |
| TASKMINT Without Targeting | **46.715746** | 0.072045 | 0.147666 |

Paired differences below are `reference loss − TaskMint Full loss`. A positive value favors Full. Intervals are exploratory 95% Student-t intervals across five seeds; overlapping data across splits makes them conditional descriptions rather than independent dataset replications.

| Dataset | Reference | Mean difference | Lower bound | Upper bound | Interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| Diabetes | Optuna | 1.722222 | -1.071643 | 4.516088 | No clear advantage |
| Breast Cancer | Optuna | 0.014571 | -0.005477 | 0.034619 | No clear advantage |
| Wine | Optuna | -0.023064 | -0.114535 | 0.068406 | Full loses on the observed mean; uncertainty includes either direction |
| Diabetes | Without Memory | 0.000000 | 0.000000 | 0.000000 | Identical observed losses |
| Breast Cancer | Without Memory | 0.000000 | 0.000000 | 0.000000 | Identical observed losses |
| Wine | Without Memory | 0.000000 | 0.000000 | 0.000000 | Identical observed losses |
| Diabetes | Without Targeting | -0.130727 | -0.365803 | 0.104350 | No targeting advantage established |
| Breast Cancer | Without Targeting | -0.003167 | -0.015665 | 0.009330 | No targeting advantage established |
| Wine | Without Targeting | -0.005706 | -0.033519 | 0.022107 | No targeting advantage established |

The targeting contrast is interpretable here because Full and cold produced identical configurations/losses. In general, targeting is isolated by cold versus no-targeting, since a Full contrast could also change memory.

All improvement methods had lower mean loss than Original. Several conditional seed intervals favor improvement over that short-trained baseline. This mostly establishes that further optimization helps a six-epoch MLP; it does not establish that the planner adds value over standard optimization. Fixed fine-tuning has the best observed mean on both classification datasets and generally uses less CPU.

## What validation failed to predict

Validation improvement did not guarantee a held-out improvement. On Diabetes seed 53, every improvement arm improved validation yet worsened test loss against Original; the raw rows retain this failure. On Breast Cancer seed 37, Optuna also improved validation but worsened test loss against Original. These cases remain in means, exports and proofs rather than being filtered out.

The group checks describe two slices of the first feature separated at a training-defined median. They can identify where loss worsens in this partition, but are not clinically or chemically established causal subgroups. Full's guarded per-split proof accepted improvement over Original in 4/5 Diabetes seeds, 4/5 Cancer seeds and 5/5 Wine seeds. Those conditional baseline checks are distinct from superiority over Optuna.

## Actual resource use

The whole primary run took **15.140625 CPU seconds and 15.187 wall seconds**, with GPU time zero. One CPU/BLAS thread was requested. Timings are measurements of this Windows run; coarse process-clock resolution makes tiny costs, including some Original costs, round to zero.

Online totals below sum all fifteen target tasks for each method. They include diagnosis, retrieval, search, validation, training and selection; common initial-model construction, final proof and offline memory donors are separate.

| Method | Online CPU seconds | Online wall seconds | Training runs | Actual epochs |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.140625 | 0.063 | 0 | 0 |
| Standard Fine-Tuning | 1.718750 | 1.763 | 15 | 703 |
| Optuna TPE | 2.796875 | 2.797 | 60 | 997 |
| TASKMINT Without Memory | 2.968750 | 2.969 | 60 | 1144 |
| TASKMINT Full | 3.062500 | 3.063 | 60 | 1144 |
| TASKMINT Without Targeting | 2.953125 | 2.986 | 60 | 1132 |

No target arm exhausted its five-second cap. Early stopping and selected sample fractions cause different realized work: for example, Cancer Optuna consumed 291 epochs across its five seeds, while cold TaskMint consumed 400. The study supports an equal-cap comparison; it must not be described as identical realized compute.

Offline donor construction added 0.609375 CPU seconds / 0.609 wall seconds, 12 training runs and 216 epochs, including the attempted Diabetes donor with no admissible regression transfer target. Shared target setup added 0.265625 CPU seconds; final proofs added 0.609375 CPU seconds. Remaining total time includes orchestration. Donor cost cannot be omitted when claiming end-to-end efficiency of Full.

## Experiment Brain and Repair Memory

The main heuristic repeatedly selected a narrow neighborhood around learning rate `.003` and stronger weight decay `.02`; it does not exhaust the admissible rate families. This is an implementation-level explanation for limited search diversity, not proof that diversity alone caused a test loss. Fixed fine-tuning can continue optimizing one trajectory to 80 epochs, while search trials each restart and receive only 20 epochs; this is a declared equal-total-epoch comparison, not equal trajectory length.

Full and cold selected exactly the same final parameters and test losses in all 15 dataset/seed pairs. Diabetes had zero compatible other-dataset donors; Full had four matching validation-only donor cases on each classification target. Retrieved donor history did not alter the outcome. The study therefore found **no measurable benefit from this retrieval/ranking implementation**. It does not show that all experience-based methods fail. Two classification datasets and one regression dataset are too few to establish reliable transfer; no regression transfer was tested.

All primary completed trial records have positive validation gain, so the number of unsuccessful validation trials is zero in this particular run. The engine retains negative records when they occur; this dataset does not estimate a reliable failure-rate advantage. Discovery time is time to validation gain and cannot be reinterpreted as time to unseen-test success.

## Completed exploratory follow-up

The separately declared `taskmint_explore` variant requires learning-rate coverage of `.003`, `.015` and `.0005` in its first three trials, then returns to the existing heuristic ranking. The parameter domain, initial checkpoint and resource ceilings are unchanged. Its configuration and rationale were frozen in `examples/research-followup/PREREGISTRATION.md` and `frozen-config.json` before execution. Seeds were `101, 131, 151, 181, 211`. Original, fixed fine-tuning, Optuna, Full and Explore produced **75 final arm evaluations**.

Follow-up report ID: `f07e45a9e02b412cbab49a8a3664382c`. Frozen configuration SHA-256: `7b6f53a6cfc9b6b7b7240e72c23b61777b619c126afee443ef3db961b46618e1`. The whole follow-up took **10.937500 CPU seconds / 10.984 wall seconds**, GPU time zero; no target arm exhausted its cap. Files remain separate from the unchanged primary evidence.

| Method | Diabetes MAE | Breast Cancer log loss | Wine log loss |
| --- | ---: | ---: | ---: |
| Original | 57.722122 | 0.167896 | 0.776985 |
| Standard Fine-Tuning | 47.992326 | **0.087137** | **0.080959** |
| Optuna | **46.592715** | 0.111312 | 0.085292 |
| TASKMINT Full | 46.725354 | 0.119005 | 0.137020 |
| TASKMINT Explore | 47.680127 | 0.106948 | 0.092692 |

Paired differences are `reference − Explore`, again using the same exploratory seed-interval formula as the primary report. The Full contrasts below are calculated directly from the recorded seed-matched rows; no model is refitted to produce them.

| Dataset | Reference | Mean difference | Lower bound | Upper bound |
| --- | --- | ---: | ---: | ---: |
| Diabetes | Full | -0.954773 | -3.597708 | 1.688161 |
| Breast Cancer | Full | 0.012057 | -0.011630 | 0.035743 |
| Wine | Full | 0.044328 | -0.047348 | 0.136003 |
| Diabetes | Optuna | -1.087412 | -3.668413 | 1.493588 |
| Breast Cancer | Optuna | 0.004364 | -0.034205 | 0.042933 |
| Wine | Optuna | -0.007401 | -0.081161 | 0.066359 |

Explore improved the observed classification means versus Full, but worsened Diabetes. It had lower mean loss than Optuna only on Cancer. Every displayed Explore contrast includes zero: the tested change does not establish a reliable benefit or superiority. Online Explore used 2.531250 CPU seconds, 60 training runs and 1039 epochs across fifteen tasks, versus Full's 2.765625 CPU seconds, 60 runs and 1077 epochs. Donor construction added 0.609375 CPU seconds for this run and is separate from both online totals. Lower measured online time with different early-stopped work is not a general efficiency result.

This hypothesis follows inspection of the primary search behavior/results. Even though its new seeds were fixed before execution, it reuses the same public datasets and overlapping examples. It is an exploratory follow-up, not independent confirmation or a replacement for the primary result. No subsequent retuning or seed changes were made in response to its test losses. Broad claims would require new independently sourced tasks and a new protocol frozen before observing their test outcomes.

## Limits of the evidence

- Three small public datasets and five dependent resplits per dataset cannot establish general superiority or robust cross-domain transfer. Seed contrast multiplicity is exploratory; the per-split bootstrap adjustment does not turn seed contrasts into a confirmatory family-wise claim.
- The initial checkpoint is deliberately short-trained. Stronger, converged baselines and larger search budgets can change method rankings. Optuna gets only four trials, with two random startup trials; this is not a full-budget evaluation of Optuna's potential.
- The comparison uses fixed-width sklearn MLPs on CPU. It does not test CNNs, transformers, LLMs, arbitrary imported model architectures or GPU acceleration.
- Validation is queried adaptively by diagnostics, epoch selection and trial selection; an inner calibration fold avoids direct fitting of temperature to validation, but adaptive overfitting remains possible.
- No subject/site IDs or validated label-preserving feature transformations are supplied. Slice analysis and input sensitivity cannot establish causal explanations or counterfactual correctness.
- Caps are checked between atomic epoch/library operations and can overshoot in other workloads. Actual costs and exhaustion state must be inspected, not inferred from configuration alone.

The reproducible finding is that additional optimization improves these short-trained models, while the current Experiment Brain, Repair Memory and targeting policies do not establish a consistent advantage over the declared conventional baselines.
