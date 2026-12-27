# Independent diagnostic replication

Command:

```powershell
.\.venv\Scripts\python.exe scripts\run-diagnosis-replication.py --seed-count 48
```

The result is `examples/engine-overhaul/diagnosis-replication.json`. It uses seeds 20,000–20,047, disjoint from the 24 frozen development seeds and all 24 earlier evaluation seeds. It uses the existing calibration unchanged. Diagnosis reads the training, calibration and validation partitions only for their assigned roles. Final test rows are not used by the diagnostic or its threshold.

## Results

| Measure | Result |
|---|---:|
| Healthy controls | 96 |
| Confirmed findings on healthy controls | 0 |
| Exact two-sided 95% FPR interval | 0–3.77% |
| FPR target (upper bound ≤5%) | Met for this evaluation scope |
| Injected observable faults | 336 |
| Expected injected findings detected | 330 (98.21%; exact 95% interval 96.15–99.34%) |
| Optimization controls | 90/96 detected (93.75%) |
| Measurement shift | 96/96 detected |
| Explicit preprocessing audit violation | 96/96 detected |
| Classification calibration stress | 48/48 detected |
| Single-injected-target matching precision | 66.13% |

The matching precision is deliberately conservative: each control has one injected target, and every additional confirmed finding is counted as unmatched. Multiple symptoms can be real simultaneously, so unmatched findings are not causal false-positive labels. Label noise without an independent review is not counted as a detectable confirmed cause.

## Interpretation

This independent synthetic iid numeric linear/binary-classification sample meets the requested 5% FPR bound without tuning to its results. It does **not** establish the same rate for CNN, Transformer, recurrent, graph, autoencoder or arbitrary uploaded models, nor does it identify causal faults. Calibration remains scoped to the existing linear numeric protocol. A future architecture-specific claim needs its own frozen development set and untouched evaluation set.
