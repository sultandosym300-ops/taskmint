# Reproducing TaskMint Research Benchmark 2.0

Run from the project root. The benchmark is local, uses no paid AI API and downloads no large model. Diabetes, Breast Cancer and Wine are bundled in the pinned scikit-learn package. Source links, exact numeric array hashes, split indices, fitted preprocessing, original checkpoint hashes, trial settings and costs are included in each JSON report.

## Install and execute

Windows PowerShell, Python 3.11:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe scripts/run-research.py --config examples/research-benchmark/config.json --out data/reproduced-primary
```

On Linux/macOS use `python3.11`, `.venv/bin/python` and the corresponding shell syntax. The study was measured on Windows; cross-platform numerical libraries and scheduling can introduce small differences. The command writes `frozen-config.json` before execution and `report.json`, `report.csv`, `report.pdf` after completion. Use a new output directory to preserve the published evidence unchanged. JSON is the authoritative machine-readable evidence; the PDF is a reading aid.

The primary configuration explicitly lists all six methods and seeds `11,23,37,53,71`, with four trials, twenty epochs, width sixteen, five seconds per arm and donor warmup enabled. Defaults may evolve; reproduce from the saved explicit configuration rather than an empty settings object. The saved run contains 90 arm rows.

## Recorded environment

Release verification: `python -m pytest -q` passed **43 tests**. The existing browser suite passed its 13 applicable scenarios; after correcting the new test's label selector, all three Research Benchmark device scenarios passed (16 total, with the two pre-existing duplicate account-isolation skips). Production Next.js export and strict TypeScript compilation passed. Batched desktop/mobile inspection found no horizontal overflow or page errors across the four benchmark evidence views. The detector ran once with an empty finding list. PDF pages were rendered with Poppler and inspected; exported numeric JSON was not recomputed to adjust results.

| Item | Primary run |
| --- | --- |
| Python | 3.11.1 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.1 |
| Optuna | 4.9.0 |
| Platform | Windows-10-10.0.26300-SP0 |
| Engine | sklearn incremental MLP, ReLU, Adam |
| Device | CPU; one requested BLAS thread; no GPU used in the recorded studies |

Dependencies are pinned in `requirements.txt`; frontend versions are pinned in `frontend/package-lock.json`. The JSON environment records the actual imported versions rather than relying on installation intent.

## Evidence identity

Published primary report ID: `a307f22592334221aa29a18d293ddf40`.

| Artifact | SHA-256 |
| --- | --- |
| `examples/research-benchmark/frozen-config.json` | `6cbfc1c550ecd304a51e19a2034abf1eab8d75e746e9566f1b2b154931bf6814` |
| `examples/research-benchmark/report.json` | `a10d0357aaba4dc100ae685a8420850bc0570ec2ed4d318786d4fc47bd13ebff` |
| `examples/research-benchmark/report.csv` | `b3d0ff9a3e1fef0ab7c1fc0c07edee4ea6dc24339711cd449a1bc9f04409e39e` |
| `examples/research-benchmark/report.pdf` | `28c09898ee3acd5be2dc8e8f4164f0c4c72103c9b6f81009dfaa77ef6b9099a0` |

These identify the published files, not byte-identical future output. UUIDs, timing fields, PDFs and environment strings change across reruns. Compare selected hyperparameters, checkpoint hashes, splits, predictions/losses and aggregate numerical results under the same dependency stack. If a very short wall/CPU cap binds, scheduling can change the completed trial/epoch count, so inspect `budget_exhausted` and actual costs before comparing. The primary run exhausted no target arm cap.

Dataset array hashes in the primary report:

| Dataset | SHA-256 |
| --- | --- |
| Diabetes | `e9c1f7559552854a24dc45b41c446ce5f79f96e5da081bcce24b57492720b3f7` |
| Breast Cancer | `cdd5f37c36cbdfc2e5ee074cec7540fac54340874afb25917a673e446270d0d0` |
| Wine | `c7e84e8e03b2b5a354287416d84d08945318450658a22a63c39973d8306c2ca4` |

## Verification

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
Push-Location frontend
npm.cmd ci
npm.cmd run typecheck
npm.cmd run build
npx.cmd playwright install chromium
$env:TASKMINT_URL = 'http://127.0.0.1:8744'
npm.cmd test -- --workers=2
Pop-Location
```

The browser URL must point to a separately started test instance with its own `TASKMINT_DB`, not the user's working database. The ordinary server command is `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8744`. Set `TASKMINT_DB` to a disposable test path in that server's terminal before starting it. Tests create their own accounts and authenticated resources.

Scientific regression guards test train-only preprocessing, disjoint partitions, checkpoint equality, real training, equal caps, reproducibility, held-out-label permutation independence, validation-only memory and actual Optuna. Metric edge tests cover exact calibration-bin boundaries and unavailable single-class ROC-AUC. Those diagnostics fixes do not change candidate selection or the published primary losses; the frozen primary files are retained.

## Interpreting replication

Equal work ceilings do not imply identical actual compute: early stopping, selected sample fractions and batch sizes change realized epochs/steps. Sum common setup once per dataset/seed, online costs per method, final proof separately and donor construction according to the declared reuse policy. Do not sum repeated `common_setup_costs` from all six rows as six separate setups.

A bootstrap interval within a fixed split and a Student-t interval across overlapping seeds answer different conditional questions. Neither turns three public datasets into independent evidence of broad superiority. Follow `SCIENTIFIC_RESULTS.md` and retain negative outcomes.

## Completed exploratory follow-up

The `taskmint_explore` learning-rate coverage follow-up used seeds `101,131,151,181,211` and completed 75 final arm evaluations. Its declarations and evidence are stored separately under `examples/research-followup`, including `PREREGISTRATION.md`, `config.json`, `frozen-config.json` and the three report formats. Reproduce it without overwriting the saved files:

```powershell
& .\.venv\Scripts\python.exe scripts/run-research.py --config examples/research-followup/config.json --out data/reproduced-followup
```

Follow-up report ID: `f07e45a9e02b412cbab49a8a3664382c`.

| Artifact | SHA-256 |
| --- | --- |
| `examples/research-followup/frozen-config.json` | `7b6f53a6cfc9b6b7b7240e72c23b61777b619c126afee443ef3db961b46618e1` |
| `examples/research-followup/PREREGISTRATION.md` | `99d85afef93d18d31ed35d60016e3d2b3ae680f9e233b0ac76d5dee0834a20db` |
| `examples/research-followup/report.json` | `aa5af6741890d5bd3faea2b23cea8909985a091d74e9f7736cc906f4f9d66cf8` |
| `examples/research-followup/report.csv` | `518c103b9514d30410096c752453495ebf95ef84080e7afc0266e361f215bdee` |
| `examples/research-followup/report.pdf` | `b59a2a54970c0ad6f7eebcdd6b85fa24d23720d98fc584723e65190404d0e872` |

The same datasets and overlapping examples make it an exploratory follow-up, even with a configuration fixed before its run. New independent tasks are needed for confirmation. Read `SCIENTIFIC_RESULTS.md` for both gains and losses; neither saved study establishes a general advantage over Optuna.

Both published runs used the CPU sklearn engine. Hardware discovery of an NVIDIA RTX 3060 does not establish an available CUDA runtime or demonstrate GPU acceleration. Any optional CUDA backend must report its actual runtime/device and verification separately; these measurements must not be relabeled as GPU results.
