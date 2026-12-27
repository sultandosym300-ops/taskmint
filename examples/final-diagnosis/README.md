# Independent diagnosis and domain evidence

These results were actually executed locally with Python 3.11, PyTorch 2.14.0+cpu, Transformers 5.23.0, PEFT 0.21.3. CUDA was not tested.

`python scripts/run-final-diagnosis.py --calibrate --evaluation-seeds 24` writes a development-only calibration before evaluation. The frozen numeric calibration uses 24 independent development controls. Evaluation uses independent seeds 10000..10023 in two synthetic linear task families. No thresholds were tuned on these evaluation outcomes.

- Healthy controls: 0/48 confirmed false positives; exact 95% interval [0, 0.07397]. Historical suspected-problem rate on these newly generated controls: 29.17%.
- Observable injected faults: 168/168 detected; exact 95% interval [0.97828, 1]. Observable shifts, reference underperformance, supplied preprocessing audits and calibration errors are distinct from unidentifiable causal faults.
- Repair memory: 8 actual source-separated donors and 12 target tasks, 6 influenced by gated evidence; memory remains OFF by default. Benefit over cold search is not established. Donor acquisition costs are included separately. Full method-level results and intervals are in report.json.

These controls do not establish reliability across natural image/text/audio domains. Supplied preprocessing audits are assertions, not discovered data-leakage facts. Statistical intervals rely on the assumptions stated in each report.
