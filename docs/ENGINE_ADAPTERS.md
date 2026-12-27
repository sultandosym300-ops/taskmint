# Engine adapter contracts

This matrix records implemented behavior and its limits. “Supported” means an executable path exists for the listed exact data format and task; it does not imply universal architecture support.

| Adapter | Input and architecture | Train/evaluate | Diagnosis and repair | Checkpoint/export | Main tests |
|---|---|---|---|---|---|
| Uploaded numeric | Strict TaskMint JSON for a bounded linear/MLP model; labeled numeric CSV up to the adapter limit | Local repair trials on fixed partitions; independent held-out proof is run once | Observable numeric diagnosis; bounded interventions from a whitelist; causal labels require explicit audit/review evidence | Original bytes retained; JSON model, safe standalone inference bundle; durable candidate checkpoints | `test_autonomy.py`, `test_autonomy_api.py`, `test_repair3_core.py`, `test_repair_api.py` |
| Built-in research | Numeric benchmark datasets; linear/MLP baselines and documented Optuna/random variants | Equal seeded protocol where the dataset/method contract permits; CPU by default; explicit optional CUDA path | Existing statistical diagnosis and controlled reference comparisons; final metrics do not choose candidates | Durable local reports/checkpoints; independent reference report is a read-only published fixture | `test_benchmark.py`, `test_benchmark_api.py`, `test_benchmark_metrics.py`, `test_research.py` |
| Vision | 8×8 grayscale Digits; fixed small PyTorch CNN | Bounded CPU epochs, validation selection and one frozen held-out proof | Reports measured task metrics and abstains from causal image-fault claims | Safe safetensors, reload validation, independent inference ZIP | `test_domains_vision.py` |
| Transformer | SMS strings; pinned BERT-tiny two-layer encoder with a linear head or LoRA/fine-tune interventions | Actual CPU transfer-learning experiment on the UCI SMS task; not a general text trainer | Explicitly returns insufficient evidence for causal faults | Safe safetensors include the fixed tokenizer/architecture manifest; reload and standalone inference are tested | `test_domains_transformer.py` |
| Physical policy | MuJoCo planar-force observations; fixed linear Gaussian PPO actor/critic | Bounded interactions, fixed/random/domain/adaptive strategies; one frozen candidate with an independent conditional promotion gate | Physical reward/conditions are measurable; no generic neural-model diagnosis | Numeric JSON checkpoint; live world jobs are pausable/resumable; a published controller drives fresh physics | `test_worlds10.py`, `test_worlds10_api.py`, `test_worlds10_core.py`, `test_worlds10_sb3.py` |

## Explicitly unsupported

There is no implemented general adapter for RNN, LSTM, GNN, autoencoder, arbitrary CNN/Transformer, PyTorch user modules, pickle, or user-supplied executable code. A request outside the fixed catalog is rejected or marked unsupported. A valid safe serialization format alone does not make an architecture compatible.

## Shared safety and evidence rules

- Model schemas reject unknown fields, invalid shapes, nonfinite values, excess size and unsupported architecture identifiers.
- User Python, pickle objects, XML and remote model code are not executed.
- Candidate training starts from a retained original; validation may select, but a frozen independent proof can still reject it. Downloads label baseline, candidate and selected versions distinctly.
- Model checkpoints describe only the named data, splits, seed, task and hardware path. Small split-level metrics do not establish architecture-wide superiority.
- The core benchmark worker enforces process-family limits. Live MuJoCo sessions are bounded and single-worker but their current training path remains cooperative in-process; it is not a hostile-code memory sandbox.

Optional PyTorch, Transformers, PEFT and safetensors dependencies are in `requirements-deep.txt`. Their CPU paths have been run on the development machine. CUDA/VRAM use has not been validated.
