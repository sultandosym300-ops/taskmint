# TASKMINT 10.0 — Phase 5 Autonomous Research Design

**Status: proposed architecture for review. No Phase 5 execution code has been started.** The Phase 5 request explicitly gates broad implementation on architecture approval. This document is the review artifact for that gate.

## 1. Preserved baseline

The design uses the published `codex/final-platform` commit `d2e8c4245e62ba53f1d36468cf3751c0c4bfd94e` as its baseline. Remote HEAD was verified at that commit. The open local checkout still has HEAD `cce0a986bebbc74a39dc22e0ebc7b70f363d67b6` and contains uncommitted Phase 4.1 files that match the already published Phase 4.1 work; they were left intact. No user data or historical result was modified.

Backups and evidence captured before Phase 5 implementation:

- Phase 4 report SHA-256: `07B7C23B6F2FF0D433A301DE8752B2B4B8A23256A68814DECA4190A287A67F23` (`examples/phase4-intelligence/report.json`).
- Compressed Phase 4.1 benchmark SHA-256: `F4F50DC1DFC33BA69C358B87D3392C63666B354B338726972880D464098F00E8` (`examples/phase4_1/benchmark.json.gz`).
- The Phase 4.1 benchmark contains 135 rows. Phase 4.1 found and fixed the single-learning-rate family lock, but it did not establish superiority over cold search, Random Search, or Optuna. Its selector uncertainty remains uncalibrated.
- The published release archive is `TaskMint-10.0-Phase4.1.zip`, SHA-256 `e1ca52319929de366f8490243b8ea7112e5a76aba640b5127f68a5b72d3f3fba`; its manifest names commit `d2e8c4245e62ba53f1d36468cf3751c0c4bfd94e` and excludes private `data/` files.
- A fresh, verified Git bundle of the published baseline is stored beside the project as `TaskMint-phase5-prework.bundle`. The prior Phase 4.1 bundle is older and is not used as the Phase 5 baseline.

## 2. Existing architecture and reusable components

The existing research execution path is:

`backend.benchmarks.Benchmarks` (owner-scoped SQLite jobs, queue, event and decision persistence) → `workers/benchmark.py` (isolated numeric child) → `research.runner.run_benchmark` (fixed benchmark loop) → `research.engine.select` (validation-only strategy selection) → frozen selections → independent test evaluation → persisted report.

Existing reusable pieces:

- `research.runner` defines datasets, manifests, seeds, method budgets and a test-after-freeze boundary.
- `research.engine` owns training and strategy selection; it must remain the only research trial executor.
- `research.intelligence` has conservative repeated-seed hypothesis classification, a finite validation-only selector, deterministic replay, test-field rejection and stop/fallback helpers. Its uncertainty is explicitly uncalibrated.
- `backend.benchmarks` already has owner-scoped `research_runs`, append-only hashed `research_decisions`, decision immutability triggers, a bounded queue and a restart path that marks ambiguous running jobs failed.
- `backend.store.Store` is the SQLite source of truth for users, model/data artifacts, run state, events and checkpoint BLOBs. It enables WAL and uses transactions for job transitions.
- `research.reporting` exports saved benchmark evidence as JSON/CSV/PDF. Phase 5 should extend report generation from stored evidence instead of recomputing experiments.
- Existing dataset loaders emit fingerprints and split manifests. Current reproducibility evidence is partial: not every result records source revision, all dependency versions, or a complete replay manifest.

Missing capabilities are a first-class research-session lifecycle, immutable hypothesis revisions, gap detection, validated experiment protocols, session-wide budget accounting, experiment dependency management, safe orchestration recovery, replay comparison, a typed evidence ledger, and claims constrained to linked evidence. `Benchmarks.recover()` currently fails active jobs after restart; it does not resume them. Phase 5 must not claim crash-resume until the required durable state exists and is tested.

## 3. Proposed data flow

```mermaid
flowchart TD
  U[Research goal + user constraints] --> S[Session service / state machine]
  S --> G[Evidence-backed gap detector]
  G --> H[Versioned hypothesis registry]
  H --> D[Protocol design templates]
  D --> V[Protocol validator / preregistration hash]
  V -->|valid + authorized| O[Research orchestrator]
  V -->|invalid| N[NEEDS_REVIEW with blocking reasons]
  O --> Q[Existing Benchmarks queue and worker]
  Q --> R[Existing research.runner and research.engine]
  R --> L[SQLite events, trial outcomes, checkpoints]
  L --> A[Scientific analysis + reproducibility comparison]
  A --> E[Immutable evidence ledger]
  E --> P[Claim-linked Markdown/JSON report]
  A --> G
  R --> T[Sealed test evaluation only after plan freeze]
  T --> L
```

The orchestrator prepares and validates protocols and coordinates jobs. It does not implement another trainer or optimizer. The existing runner continues to execute `TaskMint cold`, Random Search, Optuna, Research Intelligence and future allowlisted methods under the same interface.

## 4. Module boundaries and interfaces

| Proposed module | Responsibility | Main interface / invariant |
| --- | --- | --- |
| `research/session.py` | Session schema, statuses, allowed transitions, revisions | `transition(session_id, expected_state, next_state, event)` uses compare-and-set; illegal transitions fail closed. |
| `research/hypotheses.py` | Immutable hypothesis versions and evidence-derived status | New wording creates a new version linked by `supersedes`; old assertions/results are never edited. One trial cannot support a claim. |
| `research/gaps.py` | Deterministic evidence gap checks | Returns typed gaps with source record IDs and missing fields; missing data is never interpreted as a negative result. |
| `research/design.py` | Experimental protocol schema, design templates and validation | `validate_protocol(protocol, available_data, constraints)` returns blocking errors and warnings before any job is queued. |
| `research/orchestrator.py` | Session cycle, dependencies, budgets, retries, cancel and recovery | Calls the existing `Benchmarks` queue and runner; never imports or invokes a second training loop. |
| `research/reproducibility.py` | Environment manifests and original/replay comparison | Compares source, config, data/split fingerprints, dependencies and artifacts before classifying outcome. |
| `research/validation.py` | Predeclared statistical checks and result quality flags | Analysis method is selected from protocol metadata, not from whichever method gives a smaller p-value. |
| `research/evidence.py` | Typed evidence record validation and claim links | Every report conclusion references evidence IDs; unsupported conclusions become `NOT AVAILABLE`/`UNVERIFIED_CLAIM`. |
| `research/reporting.py` (extend `research/reporting.py`) | Regenerate report from frozen ledger records | JSON and Markdown are required; PDF remains optional. No new experiment is launched during report generation. |
| `backend/benchmarks.py` and migrations | Owner-scoped durable session/protocol/evidence records | SQLite transactions, foreign keys, unique idempotency keys and append-only triggers; artifact payloads stay in SQLite BLOBs where the current storage model requires durable results. |

### Proposed persistent records

- `research_sessions`: stable session ID, owner, goal, constraints, budget envelope, current state, created/updated timestamps and canonical config hash.
- `research_session_events`: append-only transition/action records with sequence, actor/mode, event payload, previous/new states and SHA-256.
- `research_hypothesis_versions`: immutable versioned hypothesis fields, status basis, supersedes link and canonical hash.
- `research_experiments`: session, hypothesis version, preregistered protocol hash, idempotency key, dependency IDs, linked existing `research_runs` job, attempt state and resource reservation.
- `research_evidence`: immutable typed evidence records linking hypothesis version, experiment/run IDs, metric rows, analysis, artifact hashes, source revision and limitations.

The session's current state is a projection of committed events. Every state update and event insertion is one `BEGIN IMMEDIATE` transaction. Duplicate protocol/replicate jobs are prevented with a unique canonical key. Retry attempts retain the same experiment and replicate identity; they are not independent evidence. Foreign-key and owner checks apply to every read/write.

## 5. Session state machine

| Current state | Allowed next states | Meaning |
| --- | --- | --- |
| `CREATED` | `PLANNING`, `STOPPED`, `FAILED` | Goal and user envelope have been recorded. |
| `PLANNING` | `READY`, `NEEDS_REVIEW`, `STOPPED`, `FAILED` | Gaps, hypothesis versions and draft protocols are being assembled. |
| `READY` | `RUNNING`, `NEEDS_REVIEW`, `STOPPED`, `FAILED` | Protocol is valid, budget is reserved and required authorization exists. |
| `RUNNING` | `ANALYZING`, `NEEDS_REVIEW`, `STOPPED`, `FAILED` | Approved jobs are active or safely queued. |
| `ANALYZING` | `VALIDATING`, `NEEDS_REVIEW`, `STOPPED`, `FAILED` | Completed results are frozen; no selector may see test outcomes. |
| `VALIDATING` | `COMPLETED`, `NEEDS_REVIEW`, `STOPPED`, `FAILED` | Statistical, reproducibility and evidence checks are running. |
| `NEEDS_REVIEW` | `PLANNING`, `READY`, `STOPPED` | User action or a new, versioned protocol is required. |
| `COMPLETED`, `STOPPED`, `FAILED` | none | Terminal; a new session is required for new work. |

Recovery does not promote ambiguous work to success. On restart, committed terminal experiment results are retained; queued jobs may be reclaimed with leases; jobs with a durable checkpoint and matching hashes may resume; jobs without a verified checkpoint move to `NEEDS_REVIEW` or `FAILED` according to the frozen retry policy. Every recovery action is an event. No artifact is removed during recovery.

## 6. Hypotheses and research gaps

A hypothesis version requires a research question, falsifiable assertion, proposed mechanism, independent/dependent variables, controls, expected direction and effect threshold, confirm/reject criteria, alternative explanations, required replicates, planned comparisons and known limitations. Status is evidence-derived and conservative: `DRAFT`, `PROPOSED`, `APPROVED`, `TESTING`, `SUPPORTED`, `REJECTED`, `INCONCLUSIVE`, `CONFLICTING_EVIDENCE`, or `ABANDONED`.

Status calculation must account for design quality, controls, independent seed/evaluation identities, interval/effect criteria and contradictory evidence. Failed/retried attempts do not add a replicate. A post-result change to the question or threshold creates a new version and cannot rewrite the original preregistration.

The first gap detector is deterministic and local. It checks the saved ledger for: untested hypotheses; too few independent replicates; conflicting effects; missing baseline or negative control; uncovered planned factor levels; absent reproducibility attempts; missing metric/split/source manifests; and incomplete comparisons. Every gap includes the records inspected and the experiment that could address it. It cannot assert literature novelty or domain-wide absence from the local database. External research stays optional and separately typed, with verified URL/DOI, source identity, retrieval time and an explicitly bounded summary.

## 7. Experiment design and preflight validation

Protocols are immutable canonical JSON with a SHA-256. They name hypothesis version, design type, arms, controls, factor levels, datasets/fingerprints, split identifiers, seeds, primary/secondary metrics, trial count, analysis plan, dependencies, compute envelope, stopping rule, test-freeze rule and retry policy.

Initial safe templates should cover controlled one-factor comparisons, predeclared replication, and ablation. Factorial, negative-control and sensitivity templates can be enabled only when their variables, contrasts and interpretation are explicit. A generic optimizer run is not automatically a scientific experiment and is not called novel.

Before queue insertion, preflight checks:

1. All datasets and operations are allowlisted and fingerprints resolve.
2. Baseline, controls, variables and metrics are complete and compatible.
3. Splits and seeds are frozen; no test value is present in selection config/history.
4. Planned comparisons and multiple-comparison handling are declared.
5. The protocol hash is not a duplicate of an existing experiment/replicate.
6. The aggregate session budget can reserve the experiment's worst-case run/epoch/time envelope.
7. Dependencies form an acyclic graph and are complete before dependent work starts.
8. The current source/environment can be recorded well enough to replay.
9. Mode authorization and allowed file/data/model operations cover the request.

Blocking errors reject queue submission and move the session to `NEEDS_REVIEW`. Warnings are persisted, not silently corrected. Test data is inaccessible to planning and trial selection interfaces by construction.

## 8. Execution, autonomy modes and safety

The orchestrator submits jobs to `backend.benchmarks.Benchmarks`; `workers/benchmark.py` continues to start the existing isolated numeric child, and `research.runner` remains the execution engine. The first implementation should default to sequential execution (`max_concurrent_jobs=1`). A later cap may raise concurrency up to an explicit session limit and the existing global queue cap, after resource accounting and collision tests pass.

Session budget is a cumulative envelope, not a per-job reset: `max_experiments`, `max_trials`, wall time, CPU time, memory and dataset/model allowlists. Reserve worst-case cost before launch, reconcile with measured use after each job, and refuse a new job if it would exceed any cap. The process monitor must terminate over-cap work, mark it interrupted, retain its event/checkpoint, and never call it successful. Retry count is finite; a retry uses the same replicate identity and cannot inflate sample size. Cancellation is idempotent.

- **ASSISTED** is the initial default: propose and validate plans, but require explicit approval before dispatch.
- **SUPERVISED AUTONOMY** executes only allowlisted plans and resource envelopes the user approved for the session.
- **BOUNDED AUTONOMY** may continue the full cycle only inside an explicit finite envelope. It cannot change production configuration, mutate datasets, delete historical results, publish candidates or access arbitrary paths.

An LLM may help draft wording only when explicitly enabled. It cannot choose evidence status, create measurements/references, approve a protocol, or turn interpretations into facts. Any proposed text is validated against typed records and linked evidence before report output.

## 9. Reproducibility and scientific validation

Each experiment manifest records code revision and dirty-tree digest, canonical protocol/config, dataset fingerprint, preprocessing, split IDs, seeds, dependency versions, OS/CPU/GPU information where available, model parameters, evaluation procedure, artifact hashes and outcome rows. Replay verifies the manifest first and refuses to call mismatched data/config the same experiment.

The result classifier uses predeclared tolerances and sample requirements:

- `EXACT_REPRODUCTION`: matching canonical inputs/environment and matching outputs within bitwise scope the backend promises.
- `NUMERICALLY_CLOSE`: same inputs with differences inside a predeclared absolute/relative tolerance.
- `STATISTICALLY_CONSISTENT`: enough independent replicates and a declared paired/appropriate interval criterion.
- `NOT_REPRODUCIBLE`: adequate data exists and the predeclared criterion fails.
- `INSUFFICIENT_DATA`: missing/changed input, too few replicates, unavailable artifact or incomplete run.

Do not infer statistical consistency from one replay. Seed identity, retry identity and independent replicate identity are different fields.

Scientific analysis checks missingness, pairing, variance, effect size/interval, practical threshold, multiple comparisons, seed sensitivity, outliers (reported, never silently deleted), selection bias and protocol deviations. P-values are supporting diagnostics, not the decision rule. Test results are evaluated only after preregistration and candidate/analysis freeze, and every test evaluation produces an auditable event with its associated experiment IDs. Test outcomes may support a final report but never feed a new session decision for that same sealed evaluation.

## 10. Evidence ledger and reports

Evidence kinds are `DIRECT_OBSERVATION`, `STATISTICAL_RESULT`, `REPRODUCIBILITY_RESULT`, `INTERPRETATION`, `EXTERNAL_EVIDENCE`, and `UNVERIFIED_CLAIM`. Each record has an immutable ID, hypothesis version, experiment/run IDs, source metric rows, analysis-plan ID, artifact references and SHA-256, code/data fingerprints, timestamp, quality flags and limitations.

A report generator reads only the committed ledger and frozen protocol. Each substantive sentence/claim carries evidence IDs and points to its measured outcome, statistical result, reproducibility status and limitations. Missing fields render `NOT AVAILABLE`. Interpretations remain labeled `INTERPRETATION`; they do not become observed facts. Markdown and JSON are required; CSV/PDF may reuse the current reporting stack. Regenerating a report does not change ledger history. Corrections append new evidence/report versions.

## 11. Acceptance and validation plan

Implementation should proceed in reviewable vertical slices after this design is approved:

1. **Domain and protocol slice:** lifecycle transition table, hypothesis versioning, deterministic gaps, protocol validation. TDD invalid transitions, test leakage, duplicates and malformed configurations.
2. **Persistence slice:** transactional schema/migrations, append-only evidence and events, unique job identity, owner isolation, hash checks and rollback tests.
3. **Orchestration slice:** adapt existing queue/runner, dependency ordering, cumulative budgets, bounded concurrency, finite retry/cancel and subprocess interruption tests.
4. **Recovery/replay slice:** SQLite-backed confirmed checkpoints, crash/relaunch matrix, changed environment/data detection, replay comparison and repeat-recovery tests.
5. **Analysis/report slice:** predeclared paired analysis, evidence links, reproducible JSON/Markdown output, missing evidence and unsupported-claim tests.
6. **Fair process benchmark:** compare the existing workflow, TaskMint + Optuna, TaskMint + Random Search, Research Intelligence and Orchestrator on identical task/split/seed/compute budgets. Report model quality separately from protocol-validity, traceability, reproducibility, recovery and completion metrics. Do not infer scientific superiority from optimizer loss alone.
7. **Release gate:** full Python, browser, platform, recovery and adversarial suites; clean fast-forward commit; ZIP hash and no private data.

Required adversarial/integration cases include invalid and post-hoc edited protocols, fabricated evidence IDs, retry counted as a replicate, crash between result commit and session transition, concurrent duplicate starts, cancellation races, budget exhaustion, DB rollback, missing/corrupt artifact, changed dataset/dependency, attempted test field injection, report with unsupported claim, and repeated recovery. Tests must use real temporary SQLite files and subprocesses for the relevant behavior, not only mocks.

## 12. Scope boundaries and approval requested

No CNN, model architecture or diagnostic-threshold changes are part of Phase 5. No UI/3D/Core/Demo work is needed. External literature is optional and will not be required for local experiments. The optimizer choice remains empirical; Random Search, Optuna and TaskMint cold stay first-class baselines. Full bounded autonomy is not considered safe until protocol validation, resource enforcement, crash recovery, append-only evidence and end-to-end audit tests pass.

**Approval gate:** please review this architecture before Phase 5 implementation starts. The first code slice after approval will be the domain/session + protocol validator and its tests; it will not dispatch experiments until that slice and its safety preflight pass. If you want changes, identify the section or constraint. If you approve, reply `Утверждаю архитектуру Phase 5` and implementation can proceed in the order above.
