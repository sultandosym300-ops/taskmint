# Engine intelligence overhaul: audit and acceptance plan

Baseline reviewed: `dfb6177` (`codex/final-platform`). The existing platform is an incremental local product, not a universal model repair system. This audit records the supported contracts before additional engine changes.

## Preservation and baseline

- A verified Git bundle is at `../TaskMint-pre-engine-overhaul.bundle`.
- `../work/taskmint-data-pre-engine-overhaul` is a separate copy of the local runtime data. Its SQLite backup passes `PRAGMA integrity_check`; the copy contains six artifacts, three legacy runs and no new research runs. The source database, user model cache and other files were not changed.
- Full baseline Python suite with the optional CPU deep-learning stack installed: 144 passed, one skipped. One third-party Transformers deprecation warning remains.
- The optional stack was missing at first: the same suite then had 138 passes, one skip and six failures caused by absent PyTorch/safetensors/Transformers packages. Installing the documented optional stack made those tests runnable.

## Current engine map and honest support boundary

| Engine area | Existing implementation | Measured boundary |
|---|---|---|
| Planning | Fixed catalog planner; optional pinned local language model can suggest catalog entries | Unknown or unsafe requests abstain. Not a general semantic planner. |
| Data and integrity | CSV/WAV validation, provenance, fingerprints, separate train/calibration/validation/memory-control/test partitions | Reviewed catalog tasks only. Arbitrary multimodal ingestion and automatic trusted labels are not implemented. |
| Diagnosis | `reliable.diagnosis` tests held-out observable signals for numeric linear/MLP-compatible uploads; separate Digits CNN and SMS Transformer paths provide domain-specific evidence or abstain | Existing independent synthetic evaluation had 0/48 healthy false positives, but the two-sided exact 95% upper bound was about 7.4%, so it did not establish the requested 5% limit. Causes such as label noise, underfitting, and missing features are not inferable from loss alone. |
| Repair | Original artifact retained; bounded whitelisted experiments start from a frozen baseline; independent proof gate selects a confirmed candidate or retains the original | Compatible numeric linear/MLP models only for uploaded repair. It does not safely execute arbitrary pickle, Python, XML or user-defined architectures. |
| Research | Equal-seed CPU task comparisons, Optuna/random/linear baselines in existing protocols, validation-only selection and held-out reporting | Existing studies do not establish general superiority or matched efficiency over AutoML suites. |
| Adapters | Numeric linear/MLP, a concrete Digits CNN, pinned BERT-tiny SMS/LoRA, and a small linear Gaussian PPO controller | RNN, LSTM, GNN, autoencoder, arbitrary CNN/Transformer and general pretrained-model repair are not implemented. They must remain reported as unsupported. |
| Scientific memory | Owner-scoped, disjoint control evidence with similarity filters and negative-transfer veto; off by default | Twelve measured comparisons tied cold search; no positive transfer benefit is established. |
| Compute | CPU/RAM/process monitoring and cancellation for benchmark workers; durable checkpoints for supported numeric/world jobs | The general benchmark worker monitors a process family. Live physical-world training is still cooperative in-process and lacks the same hard RSS/process isolation. CUDA/VRAM was not tested in this environment. |
| Knowledge and scientist | Bounded metadata sources; optional advisor is proposal-only and cannot pass a proof gate | No automatic rights/label truth, and no live external scientist utility claim. |

## Work sequence

1. **Audit and preservation — complete.** Map actual modules, run the existing suite, create code and user-data backups, record limitations before changing scientific behavior.
2. **Diagnosis evidence — first slice complete.** Preserve the frozen calibration and prior evaluation. `examples/engine-overhaul/diagnosis-replication.json` uses 48 new seeds (20,000–20,047), 96 clean controls and 336 injected observable faults. It had 0/96 clean false positives; the exact two-sided 95% upper bound is 3.77%, so the 5% criterion is met on this synthetic iid numeric linear scope. Thresholds and calibration were unchanged; the new seed IDs overlap neither development nor the old evaluation. Detected 330/336 injected observables (98.21%); optimization was detected in 90/96, measurement shift 96/96, preprocessing audit 96/96 and classification calibration 48/48. Single-injected-target precision is 66.13% because several observable findings can co-occur; unmatched findings are not proof that those secondary observations are false causes. This is not architecture-wide or causal validation.
3. **Autonomous repair integrity — audit next.** Add adversarial/integration checks around baseline immutability, candidate lineage, equal budgets, independent proof and rollback. Do not promote unsupported architecture repairs.
4. **Research and data integrity — audit next.** Review split creation, repeated-seed dependence, final-test separation, paired uncertainty, matched compute and ablations. Keep non-comparable costs explicitly marked.
5. **Adapter contract — audit next.** Publish an architecture/operation capability matrix from executable tests; unsupported RNN/LSTM/GNN/autoencoder operations must return a clear unsupported result.
6. **Memory and compute — audit next.** Keep memory gated unless transfer is beneficial; move hard limits/recovery to every long-running path where practical, with explicit behavior for world workers.
7. **Integration and release — local verification complete; clean GitHub snapshot pending.** Two API-loaded immutable reports were preserved byte-for-byte and given deterministic gzip copies: 25,746,509→2,421,063 bytes and 2,476,117→411,180 bytes. SHA-256 sidecars verify decompressed bytes; APIs prefer gzip and retain a legacy uncompressed fallback. The package builder omits the uncompressed twin when a gzip copy exists. The archive passed integrity and required-file checks. Final full Python suite: 153 passed, one skipped, two instances of the same third-party Transformers deprecation warning. Browser release suites: 31 passed, two expected responsive-profile skips. A source snapshot still needs to be refreshed on GitHub.

## Rules for new claims

- A clean control set cannot be reused to fit margins. The historical 48-control set and its report stay unchanged.
- A failed fresh holdout is reported as a failed criterion; it does not authorize tuning to that holdout.
- For architecture-specific evidence, tests and data remain scoped to the exact implemented adapter and task. No transfer to untested architectures is implied.
- UI labels, examples and benchmark reports must distinguish trained artifacts from new training and actual measurements from explanation text.
