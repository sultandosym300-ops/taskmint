# Scientific Benchmark 3.0 protocol

This is an exploratory, frozen study. Main configuration: `examples/repair-scientist/config.json` and PREREGISTRATION.md. Controlled cases use three independent generation seeds, two model families and ten recipes. The 108 case/family/seed combinations have eight arms: Original, Standard Fine-Tuning, Optuna, Data-Centric, actual/ported TaskMint 2.0, TaskMint 3.0 cold/full and an explicitly advantaged specialist. The companion `examples/repair-natural/config.json` specifies 126 evaluations on three measured datasets, with seven ordinary arms and no known causal labels.

All arms in a comparison share train/calibration/validation/test data, an original checkpoint, the primary metric and resource ceilings. Each search arm has three attempts × twelve epochs, with a two-second inclusive CPU/wall cap. The continuous fixed fine-tuning run has the same 36-epoch ceiling. Initial training, proof and donor generation are separately recorded. OOF diagnostics and other auxiliary fits are included in online timing and counted separately from gradient training runs. Equal ceilings do not imply equal realized compute. Atomic calls can overshoot and the parent deadline is a final bound.

Model initialization is intentionally varied by the injected recipe, identically for all arms: insufficient capacity, excess capacity, or an inadequate initial learning rate are declared interventions. The baseline receives six epochs normally or twenty-four in the overfit recipe. This limits what improvement over Original proves. Capacity repairs preserve initial function but change final architecture; parameter counts and mapping are explicit.

Diagnosis evaluation is separate from held-out quality. Injected recipe labels remain outside selection. Marginal shift tests cannot establish concept/label-shift causes; missing information is not uniquely identifiable. Explicit leakage/preprocessing audit fields make those audit cases easier than discovering arbitrary hidden leakage. Natural data has unknown causes, so no natural diagnostic accuracy is fabricated.

Independent proof evaluates baseline versus each frozen candidate, group regressions and adjusted per-split bootstrap intervals. Across-seed mean differences against ordinary/specialist baselines are descriptive and exploratory. Natural-data resplits overlap; three seeds and many contrasts are not a confirmatory population-level superiority test. Any loss, inconclusive result or unsuccessful diagnosis remains in the export.

Reproduce without overwriting published records:

```powershell
& .\.venv\Scripts\python.exe scripts/run-repair-study.py --config examples/repair-scientist/config.json --out data/reproduced-repair3-controlled
& .\.venv\Scripts\python.exe scripts/run-repair-study.py --config examples/repair-natural/config.json --out data/reproduced-repair3-natural
```

The script writes frozen configuration and normalized source-code hashes before execution. JSON is authoritative, CSV contains complete per-arm records, and PDF is a reading aid. Framework/host versions, dataset hashes, indices, checkpoints, decisions, costs, truth scopes and limitations remain in the record.

Official interfaces checked: [SGDClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html), [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html), [leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html), [Optuna TPE](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html).
