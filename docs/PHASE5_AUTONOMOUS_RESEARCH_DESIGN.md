# TASKMINT 10.0 — Phase 5 Autonomous Research Design

**Status: architecture baseline with a partial implementation in progress. Release and scientific acceptance gates remain open.** The architecture below remains the intended contract. Section 14 records what code exists and what is still blocked; a design statement is not proof of an implemented guarantee.

## 1. Preserved baseline

The Phase 5 code baseline is the published `codex/final-platform` commit `d2e8c4245e62ba53f1d36468cf3751c0c4bfd94e`. The latest remote HEAD is `38a956685bf9d91ee1b9854a60b36a04cc39946a`, a documentation-only Phase 5 design commit. The open local checkout still has HEAD `cce0a986bebbc74a39dc22e0ebc7b70f363d67b6` and contains uncommitted Phase 4.1 files plus this local design revision; these changes were not reset, cleaned or discarded. No user data or historical result was modified.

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
  R -->|SelectionView only| L[Validation history and trial results]
  L --> A[Scientific analysis + reproducibility comparison]
  A --> E[Immutable evidence ledger]
  E --> P[Claim-linked Markdown/JSON report]
  A --> G
  R --> F[Frozen protocol, candidate and analysis hash]
  F --> T[Separate sealed test evaluator]
  T -->|sealed result only| E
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
- `research_experiments`: session, hypothesis version, preregistered protocol hash, canonical experiment key, dependency IDs and linked existing `research_runs` job. `UNIQUE(session_id, experiment_key)` makes exact resubmission idempotent.
- `research_replicates`: experiment ID, replicate key, independent-unit/seed specification and result. `UNIQUE(experiment_id, replicate_key)` prevents one replicate from being counted twice.
- `research_attempts`: attempt ID, replicate ID, attempt number, state, worker ID, monotonically increasing fencing generation, lease heartbeat/expiry, cancellation request and bounded retry metadata. `UNIQUE(replicate_id, attempt_no)`.
- `research_checkpoints`: attempt ID, monotonically increasing sequence, BLOB, BLOB SHA-256, model/checkpoint fingerprint, protocol/source/environment hashes and the fencing generation that committed it.
- `research_session_budgets` and `research_budget_reservations`: limits and reserved/consumed accounting, plus one idempotent reservation record per experiment envelope.
- `research_holdout_reservations`: globally unique holdout identity, frozen candidate/protocol/analysis/family identities, one-use authorization hash and lifecycle state. `UNIQUE(holdout_key)` is the reuse barrier; an evaluation-family or protocol key is not sufficient.
- `research_sealed_evaluations` and `research_test_access_events`: immutable sealed result and append-only access audit.
- `research_evidence`: immutable typed evidence records linking hypothesis version, experiment/run IDs, metric rows, analysis, artifact hashes, source revision and limitations.

The session's current state is a projection of committed events. Every state update and event insertion is one `BEGIN IMMEDIATE` transaction. Job creation, replicate identity, budget reservation and the corresponding audit event are inserted in one transaction. On exact duplicate submission, the API returns the existing experiment/job; the same idempotency key with a different canonical payload is a conflict. Foreign-key and owner checks apply to every read/write.

### Canonical identities and retry accounting

- `experiment_key = SHA256(canonical(preregistered protocol))`. The canonical protocol includes hypothesis version, controls/arms, data and split fingerprints, analysis plan, baseline, resource envelope and stopping/retry rules; timestamps and presentation text are excluded.
- `experiment_id` is a stable ID derived from the session ID and `experiment_key`. Submitting the same protocol to the same session returns the existing experiment. A changed protocol is a new experiment version/key and must be reviewed again.
- `replicate_key = SHA256(canonical(independent replicate specification))`. It includes the predeclared seed and independent sampling/split identity. A new replicate is created only when the protocol says the seed/sample is an independent observation; rerunning the same seed is not automatically independent.
- `attempt_id` is a unique execution-attempt ID under one replicate. A retry increments `attempt_no`, retains the same `replicate_id` and can contribute at most one terminal result. Failed attempts and retries never increase inferential sample size.

SQLite constraints are the final duplicate guard, not an in-memory check. A single `BEGIN IMMEDIATE` transaction validates the idempotency key, inserts/returns the experiment, creates only absent replicate rows, creates attempt/job rows, reserves budget and appends an event. Result commit, attempt terminal state, replicate terminal result, budget reconciliation and event append are likewise atomic. A retry uses a new attempt row but the same replicate row.

## 5. Session state machine

| Current state | Allowed next states | Meaning |
| --- | --- | --- |
| `CREATED` | `PLANNING`, `STOPPED`, `CANCELLED`, `FAILED` | Goal and user envelope have been recorded. |
| `PLANNING` | `READY`, `NEEDS_REVIEW`, `STOPPED`, `CANCELLED`, `FAILED` | Gaps, hypothesis versions and draft protocols are being assembled. |
| `READY` | `RUNNING`, `NEEDS_REVIEW`, `STOPPED`, `CANCELLED`, `FAILED` | Protocol is valid, budget is reserved and required authorization exists. Current capability gate rejects `RUNNING` until the isolated evaluator and worker controls are accepted. |
| `RUNNING` | `CANCELLING`, `ANALYZING`, `NEEDS_REVIEW`, `FAILED` | Approved jobs are active or safely queued. A cancel request first enters `CANCELLING`. |
| `CANCELLING` | `CANCELLED`, `NEEDS_REVIEW`, `FAILED` | Cancel requests are recorded; active attempts and reservations remain held until process termination is verified. |
| `ANALYZING` | `VALIDATING`, `NEEDS_REVIEW`, `CANCELLING`, `FAILED` | Completed results are frozen; no selector may see test outcomes. |
| `VALIDATING` | `COMPLETED`, `NEEDS_REVIEW`, `CANCELLING`, `FAILED` | Statistical, reproducibility and evidence checks are running. |
| `NEEDS_REVIEW` | `PLANNING`, `READY`, `CANCELLING`, `STOPPED`, `CANCELLED`, `FAILED` | User action or a new, versioned protocol is required. |
| `COMPLETED`, `CANCELLED`, `STOPPED`, `FAILED` | none | Terminal; a new session is required for new work. |

### Lease, fencing, checkpoint and recovery contract (design; primitives partially implemented)

The lease-aware version of `Benchmarks.claim()` is the single claim point for a research job and its linked `research_attempts` row. Claim is made in `BEGIN IMMEDIATE`. A successful claim writes `lease_owner`, `lease_generation`, `heartbeat_at` and `lease_expires_at`; the generation is a monotonically increasing fencing token. The worker heartbeats before one third of the lease interval has elapsed. Heartbeat, event, checkpoint and result writes must include `attempt_id`, owner and current fencing generation and must verify that the lease has not expired. A stale token, expired lease or mismatched owner is rejected in the same transaction. Wall-clock UTC is used for persisted expiry; one TaskMint supervisor/database clock is authoritative. A worker cannot renew an already expired lease.

When a lease expires, a recovery coordinator first fences it by atomically incrementing the generation and recording the prior worker as stale. It then asks the process supervisor to terminate/confirm exit of that worker before releasing its concurrency or memory reservation. A replacement worker can claim only the new generation. Even if the old process continues running, its writes fail the token/state check and it cannot publish a result. If process termination cannot be confirmed, the attempt remains quarantined and its reservation/concurrency slot remains held; the session moves to `NEEDS_REVIEW` rather than starting overlapping work.

A checkpoint is resumable only if its BLOB hash, schema, attempt/replicate IDs, sequence, source snapshot, protocol, dataset/split manifest, environment policy and fencing generation verify, and the runner declares that the saved state includes every required optimizer/model/RNG/progress component. Writes are atomic SQLite BLOB + metadata + event transactions. Recovery selects the latest fully committed checkpoint; a partial file is never a checkpoint. Missing/corrupt/mismatched state is not repaired by guessing: keep artifacts, mark the attempt `NEEDS_REVIEW`/`FAILED`, and either retry the same replicate under its declared policy or stop. The current `research.runner` does not persist a resumable training checkpoint for every research trial, so those trials cannot be described as resumable until that behavior is implemented and tested.

`Benchmarks.recover()` currently marks all `running` research jobs `failed` on service recovery. That remains the compatibility behavior for legacy jobs without lease/fence/checkpoint metadata: do not silently requeue them or claim they resumed. The proposed lease-aware recovery must be introduced as a versioned migration/path, tested against stale workers and only then used for new orchestrated jobs. Existing `Benchmarks.cancel()` changes job state but does not itself prove that a running child has stopped; the orchestrator must use a cancel-request/acknowledgement/fencing protocol before releasing resources. Every lease expiry, fence, cancellation, checkpoint decision and recovery action is an immutable event. No artifact is removed during recovery.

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
3. Splits and seeds are frozen; the selection config/history schema cannot represent test values.
4. Planned comparisons and multiple-comparison handling are declared.
5. The protocol hash is not a duplicate of an existing experiment/replicate.
6. The aggregate session budget can reserve the experiment's worst-case run/epoch/time envelope.
7. Dependencies form an acyclic graph and are complete before dependent work starts.
8. The current source/environment can be recorded well enough to replay.
9. Mode authorization and allowed file/data/model operations cover the request.

Blocking errors reject queue submission and move the session to `NEEDS_REVIEW`. Warnings are persisted, not silently corrected.

### Holdout protection: component status

These are separate components. Persistence primitives do not establish a protected evaluation lifecycle.

| Component | Current code | Tested behavior | Actual status / limit |
| --- | --- | --- | --- |
| Selection capability without test data | No `SelectionView` implementation. `research.runner.run_benchmark` calls `load_task()` and keeps `TaskData.test_x/test_y` in the same worker process. | Existing `tests/test_phase4_evaluation.py` tests ordering/markers, not OS-level data exclusion. | **Not implemented.** The worker can access test arrays and test-derived fields. |
| Holdout reservation | `backend/phase5_schema.py` defines `research_holdout_reservations`; `holdout_key TEXT NOT NULL UNIQUE` is a SQLite uniqueness constraint. `Orchestrator.reserve_holdout()` uses `BEGIN IMMEDIATE` and checks the row. | `tests/test_phase5_orchestration.py::test_holdout_identity_is_global_across_protocol_and_family_and_same_retry_reuses_result` checks a differing candidate/family is rejected through the repository. | **Persistence primitive implemented.** SQLite prevents duplicate identical `holdout_key` values globally. The method accepts an arbitrary caller-supplied SHA-256 string and does not verify that it represents the actual dataset fingerprint/split/test partition. Alternate keys for the same underlying partition can bypass this uniqueness rule. |
| Frozen evaluation identity | `Orchestrator.reserve_holdout()` hashes holdout key, candidate hash, experiment protocol hash, analysis hash and family into `evaluation_key`. | Same test covers one conflict case. | **Partial.** Candidate hash is format-checked but not resolved to an immutable candidate artifact or verified as the candidate produced by the experiment. |
| One-use authorization | Reservation stores `authorization_sha256`; `begin_holdout_evaluation()` compares the supplied token and atomically changes `RESERVED` to `EVALUATING`. Same-key reservation retry does not return a token. | Same test begins once with a live child PID and asserts duplicate reservation does not reissue authorization. | **Internal state primitive implemented; lifecycle not integrated.** PID existence and inequality with current PID do not prove the process is a restricted evaluator or child of a trusted supervisor. |
| Sealed result storage and retry | `research_sealed_evaluations` has immutable update/delete triggers. `seal_holdout_evaluation()` stores arbitrary canonical JSON supplied by its caller. `reserve_holdout()` returns the stored row after verifying its digest for an exact key. | Same test seals a synthetic `{"metric": .4}` object and confirms the exact-key call returns it. | **Storage/idempotent return tested; evaluation not implemented.** No test data is read or scored by this path, and the test does not show that a retry avoids actual test access because no evaluator exists. |
| Test-access audit | `research_test_access_events` has immutable update/delete triggers. The three methods append reserve, authorization and seal events. | The holdout test exercises those writes, but does not verify event hash integrity, tampering rejection or real test-data reads. | **Audit-record primitive only.** There is no evaluator access event because no evaluator or test-data access path exists. |
| Separate evaluator and OS isolation | No evaluator module or dispatch path. `begin_holdout_evaluation()` only checks that a PID currently exists. | No evaluator acceptance test. | **Not implemented.** No test bytes may be exposed through Phase 5; session transition to `RUNNING` rejects dispatch. |

There is also an owner-isolation gap in the same-key retry branch: after an owner-scoped session/experiment check, `reserve_holdout()` looks up the globally unique fingerprint and returns a sealed result when `evaluation_key` matches, without requiring the prior row's owner/session to match. Since session/owner are not included in `evaluation_key`, an identical public candidate/protocol/analysis/family can potentially retrieve another owner's sealed JSON through this internal method. There is no API route for this method today, but the repository behavior is not owner-safe.

The uniqueness guarantee is therefore precisely: **SQLite prevents reuse of the same supplied fingerprint string**. It does not prove uniqueness of the underlying held-out examples. The selector/test capability boundary remains absent; `Benchmarks._contains_test_outcome` is not a substitute.

## 8. Execution, autonomy modes and safety

The orchestrator submits jobs to `backend.benchmarks.Benchmarks`; `workers/benchmark.py` continues to start the existing isolated numeric child, and `research.runner` remains the execution engine. The first implementation defaults to sequential execution (`max_concurrent_jobs=1`). A later explicit cap may raise concurrency up to the session limit and existing global queue limit only after lease, resource reservation and collision tests pass.

The session memory cap is enforced by OS process-tree containment, not by sampled RSS alone: Windows Job Object process-memory limits on Windows and a cgroup limit on Linux. If the host cannot create, attach and verify the limit, it must reject BOUNDED AUTONOMY and any session that promises a hard memory ceiling. A warning-only measurement is not a hard cap.

### Atomic cumulative budget reservation (design; admission/accounting primitives implemented)

Each session has immutable limits and a transactional current ledger. **Admission** checks cumulative experiment/trial/CPU/wall usage plus active reservations, while peak memory and concurrent job counts apply only to active reservations. **Accounting** records actual CPU/wall/trials and peak memory separately, including overruns. Lifetime peak memory is not accumulated as CPU time is. Every job declares a worst-case reservation, including its finite retry allowance and bounded stopping/epoch cap, before it is queued.

Admission executes in one `BEGIN IMMEDIATE` transaction: read the session ledger, verify every dimension, insert the experiment/replicate/attempt and idempotent reservation, increment `reserved`, and append the reservation event. Concurrent submitters serialize on this transaction; exactly one may reserve the final available budget. Duplicate idempotency returns the prior job without reserving twice.

On a verified terminal result, the worker's fence-valid measured usage is added once to `consumed`; the full reservation is removed and unused reserved capacity is released. A queued cancellation atomically cancels the job and releases the reservation. A running cancellation transitions session `RUNNING → CANCELLING`, marks attempts `cancel_requested`, and retains reservation, worker slot and memory until a fence-valid acknowledgement or stale-worker fencing plus confirmed process exit. Only then can it transition to `CANCELLED`, charge measured usage and release unused capacity. Cancellation does not erase consumed usage or create a successful replicate.

All retry attempts are covered by the initial worst-case reservation. Each retry draws from that reservation, uses the same replicate identity, and cannot extend the session budget implicitly. If policy permits a new retry after reconciliation, it requires a new atomic reservation from remaining budget and still retains the same replicate identity. A crash with trustworthy checkpoint/heartbeat counters reconciles from those counters. If actual usage is unknown, conservatively charge the remaining reservation as consumed and release it; do not refund guessed-unused work. Do not free peak-memory/concurrency reservations while the old process may still be alive.

An atomic training epoch may overshoot a time/CPU reservation before control returns. The monitor must stop the child at the first safe boundary and record actual overshoot. If reported actual usage exceeds reservation, charge actual usage, set an explicit budget-overrun flag, prohibit all new session jobs, and move the session to `NEEDS_REVIEW`/`STOPPED`. Never clamp the report to the reservation or present the session as within budget. The contract can prevent concurrent submissions from oversubscribing the declared envelope; it cannot promise zero physical overshoot for an uninterruptible operation. All reservations, reconciliations, releases, overruns and crash estimates are immutable audit events.

Lease, cancellation and budget accounting share the same attempt identity and fencing generation. A worker can reconcile or commit usage only with the active fence. `Benchmarks.recover()` does not currently implement this contract; existing running jobs are failed and their use must be reconciled conservatively before any new work is admitted.

- **ASSISTED** is the initial default: propose and validate plans, but require explicit approval before dispatch.
- **SUPERVISED AUTONOMY** executes only allowlisted plans and resource envelopes the user approved for the session.
- **BOUNDED AUTONOMY** may continue the full cycle only inside an explicit finite envelope. It cannot change production configuration, mutate datasets, delete historical results, publish candidates or access arbitrary paths.

An LLM may help draft wording only when explicitly enabled. It cannot choose evidence status, create measurements/references, approve a protocol, or turn interpretations into facts. Any proposed text is validated against typed records and linked evidence before report output.

## 9. Reproducibility and scientific validation

### Source and environment preservation (design; source snapshot capture implemented, replay incomplete)

Each experiment manifest records canonical protocol/config, source revision, dataset and split fingerprints, preprocessing, seeds, dependency manifest, OS/CPU/GPU information where available, model parameters, evaluation procedure and artifact hashes. A source digest is only an integrity check; it cannot reconstruct source files. Replay therefore needs the actual source state:

- For a clean tree, persist the Git commit object history needed to check out that commit (for example, an immutable Git bundle/source artifact) and verify that the source tree hash matches.
- For a dirty tree, persist an immutable content-addressed source snapshot containing the actual tracked tree plus staged, unstaged and permitted untracked source/resource files, along with its base commit. A patch/digest without untracked contents is insufficient. Exclude private `data/`, credentials and virtual environments; record exclusions. If a required source file cannot be included or snapshot policy is ambiguous, reject exact replay.
- Store the bundle/snapshot bytes or a durable artifact reference whose retention and retrieval are guaranteed. Do not store only a URI to a mutable branch or only a SHA-256.

The dataset manifest also needs reconstructible data bytes or a durable, immutable versioned dataset artifact, in addition to a fingerprint. For private datasets, store that snapshot only in the owner-scoped protected artifact store and never include it in a release ZIP or public Git bundle. A fingerprint can detect a changed or missing dataset but cannot recreate it. If dataset bytes cannot be retained under the user's privacy/retention constraints, replay is refused and classified `INSUFFICIENT_DATA`.

The dependency/environment manifest includes Python implementation/build and ABI, exact resolved package names/versions and artifact hashes (or immutable environment-image digest), OS/kernel and architecture, CPU model, accelerator model/driver/runtime, BLAS/runtime libraries, thread settings and determinism-related settings. A `pip freeze` listing is useful evidence but is not sufficient by itself to reconstruct compiled wheels or system libraries. If exact package artifacts or environment image are unavailable, record the limitation and do not call the environment exactly reproducible.

Replay verifies and restores the source snapshot and environment before execution. A changed source tree, dataset/split fingerprint, dependency artifact or protocol is a different experimental condition, not a failed replay of the same condition: record the comparison as `INSUFFICIENT_DATA` for reproduction of the original and create a new experiment identity for the changed condition. If the source snapshot is missing, refuse replay. A hardware change prevents `EXACT_REPRODUCTION`; it may qualify as `NUMERICALLY_CLOSE` only under a predeclared cross-hardware tolerance and matching software/data, or `STATISTICALLY_CONSISTENT` only with the predeclared independent replicates. Otherwise return `INSUFFICIENT_DATA`. A same-condition replay that runs with adequate data but violates its predeclared criterion is `NOT_REPRODUCIBLE`.

### Statistical analysis policy (design; limited analysis utilities implemented)

The statistical template and its assumptions are fixed in the canonical analysis plan before any outcome is observed. A runner cannot switch templates after seeing effect direction, p-value or interval. Initial templates are limited to continuous primary metrics such as MAE/RMSE/log loss:

| Template | Design preconditions | Frozen estimate and uncertainty |
| --- | --- | --- |
| `paired_continuous_t_v1` | Same dataset fingerprint, split/holdout identity, seed/replicate pairing and common baseline; complete pairs only; paired-difference assumptions declared. At least 5 complete independent pairs for an inferential result. | Mean paired difference in declared direction, 95% paired t interval, paired effect size `d_z`, and paired test as supporting evidence. |
| `independent_continuous_welch_v1` | Independent sampling units and no overlap between arm samples; a protocol cannot label overlapping seeds/splits independent. At least 5 observations per arm. | Welch mean difference, 95% Welch interval, Hedges' g and Welch test as supporting evidence. |
| `factorial_2x2_linear_v1` | Predeclared 2×2 factors, full-rank design, independent and unblocked replicate units, no missing cells and at least 5 observations per cell. Paired/blocked factorial designs are unsupported by this template. | Predeclared main/interactions contrasts, 95% model-based t intervals and effect estimates; residual/model diagnostics are reported. |

The `n >= 5` floor is not a power guarantee. A confirmatory protocol also needs a predeclared practical effect threshold and a sample-size/power basis tied to independent prior variance evidence; the proposed default planning target is 80% power at two-sided alpha 0.05. Without that basis, the work can be labeled exploratory but cannot produce a `SUPPORTED`/`REJECTED` confirmatory status. Fewer observations, missing pairs/cells, non-finite results, rank deficiency, unavailable variance basis, or a failed predeclared assumption check returns `INSUFFICIENT_DATA`; do not silently substitute a favorable method. A failed design assumption can be addressed by a newly preregistered experiment/analysis version, not by retroactively switching methods.

Pair only when protocol identities make the same independent units comparable (including matching data/split and seed). Otherwise use the independent template only if the units genuinely do not overlap. Multiple-comparison families and the primary contrast are listed before execution. A single primary contrast uses its predeclared 95% interval; a family of confirmatory contrasts uses Holm adjustment at the predeclared alpha (default 0.05). Secondary unregistered comparisons are exploratory and cannot support confirmatory status. Outlier diagnostics and missingness are reported; rows are never dropped after observation unless the exclusion rule was predeclared. Statistical significance is not enough: interpretation also requires effect size/interval against the practical threshold, seed sensitivity, design quality and reproducibility.

### Sealed evaluation lifecycle

Only the final evaluator can consume test partition references, and only after the frozen protocol/candidate/analysis hashes and one-use holdout reservation commit. Its output is stored in a sealed result namespace and accessible to analysis/report generation, never to selection history, hypothesis acquisition or the runner's next-decision API. The session leaves `RUNNING` before the test evaluator starts and cannot return to it afterward. A same-candidate retry is the same evaluation identity; any different candidate against that sealed test is rejected. Further tuning requires a fresh, separately authorized holdout and a new experiment. This is a design contract for Phase 5; the current same-process runner is not yet a sufficient enforcement boundary.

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

Implementation and acceptance work proceeds in reviewable vertical slices:

1. **Domain and protocol slice:** lifecycle transition table, hypothesis versioning, deterministic gaps, protocol validation. TDD invalid transitions, test leakage, duplicates and malformed configurations.
2. **Persistence slice:** transactional schema/migrations, append-only evidence and events, unique job identity, owner isolation, hash checks, leases/fencing, budget ledger and rollback tests.
3. **Orchestration slice:** adapt existing queue/runner, dependency ordering, cumulative reservations, bounded concurrency, finite retries/cancel and subprocess interruption tests.
4. **Recovery/replay slice:** verified SQLite checkpoints, stale-worker fencing, crash/relaunch matrix, changed environment/source/data detection, replay comparison and repeat-recovery tests.
5. **Analysis/report slice:** predeclared statistical templates, evidence links, reproducible JSON/Markdown output, missing evidence and unsupported-claim tests.
6. **Fair process benchmark:** compare the existing workflow, TaskMint + Optuna, TaskMint + Random Search, Research Intelligence and Orchestrator on identical task/split/seed/compute budgets. Report model quality separately from protocol validity, traceability, reproducibility, recovery and completion metrics. Do not infer scientific superiority from optimizer loss alone.
7. **Release gate:** full Python, browser, platform, recovery and adversarial suites; clean fast-forward commit; ZIP hash and no private data.

Required adversarial/integration cases include:

- **Lease/recovery:** two workers claim the same queued job; heartbeat expiry; stale worker heartbeat/result/checkpoint attempts after fencing; invalid checkpoint hash/schema/manifest; crash around checkpoint transaction; legacy `Benchmarks.recover()` job remains failed; no retry before old process fencing and confirmed exit; repeated recovery is idempotent.
- **Budget:** two concurrent submissions compete for the last budget and only one reserves it; duplicate admission reserves once; queued cancellation releases all; running cancellation holds reservation until acknowledgement/fencing; crash with known and unknown use; bounded retries consume the original envelope; actual use beyond reservation is visible and prevents new jobs; missing hard memory enforcement blocks bounded mode.
- **Test isolation:** selection view has no test attributes or handle; unknown `test_*` fields are rejected; test metrics never enter selection history; evaluator refuses pre-freeze access; frozen protocol/candidate/analysis hashes are required; a different candidate cannot use the same sealed holdout; same-candidate retry preserves evaluation identity.
- **Identity:** exact resubmission returns the existing job; same idempotency key with changed payload conflicts; a duplicate seed is not another replicate; predeclared independent replicate creates exactly one row; retries create attempts under one replicate; concurrent submissions are constrained by SQLite uniqueness.
- **Statistics:** each template's minimum count and design preconditions; incomplete pairs, missing cells and non-finite values yield `INSUFFICIENT_DATA`; post-result template changes are rejected; multiplicity family is frozen; effects and intervals reproduce from raw rows; missing power/variance basis cannot yield confirmatory status.
- **Source/replay:** clean commit bundle restores exact source; dirty snapshot includes staged, unstaged and permitted untracked files; digest-only or omitted-untracked snapshot is refused; changed source/data/dependencies create a new experiment identity and cannot be called an original replay; hardware change cannot be `EXACT_REPRODUCTION`; adequate same-condition divergence is `NOT_REPRODUCIBLE`.
- **Evidence/report:** fabricated evidence ID, missing artifact, unsupported report claim, and repeated report generation without ledger mutation.

Tests must use real temporary SQLite databases and subprocesses for worker/crash/resource behavior, not only mocks. The subset implemented and passed is listed in Section 14; every other item remains an open acceptance criterion.

## 12. Review revisions and remaining assumptions

| Required review finding | Revised sections |
| --- | --- |
| Recovery, leases, heartbeat, fencing and checkpoint verification | 4 (records), 5 (worker lease and recovery contract), 8 (resource ownership), 11 (recovery tests) |
| Atomic cumulative budget reservation | 4 (budget records/transactions), 8 (reservation, cancellation, crash, retry and overrun rules), 11 (concurrency and reconciliation tests) |
| Enforceable test-data isolation | 3 (data flow), 7 (separate selection/evaluator capabilities and seal), 9 (test lockout), 11 (isolation tests) |
| Canonical idempotency, replicate and attempt identity | 4 (identity formulas, unique constraints and transaction boundaries), 8 (retry accounting), 11 (identity tests) |
| Statistical analysis policy | 9 (supported templates, preconditions, estimates, intervals, multiplicity and `INSUFFICIENT_DATA`), 11 (analysis tests) |
| Dirty-source and environment replay | 9 (actual source/dependency snapshots and changed-environment classification), 11 (snapshot/replay tests) |

Remaining assumptions and limitations:

- Existing `Benchmarks.recover()` marks running jobs failed. Phase 5 startup fences expired attempt rows and quarantines them for review; worker-integrated lease renewal, process confirmation, retry orchestration and complete-checkpoint resume remain future work.
- Existing cancellation changes database state but does not prove process-tree exit. Reservations and worker slots must remain held until a future acknowledgement/fencing protocol verifies termination.
- The current `research.runner` keeps test arrays in the parent `Task` object. Its current call boundary is not strong isolation; the proposed separate selection/evaluator interfaces are not implemented.
- Current research trial execution does not preserve complete optimizer/model/RNG state for resumable checkpoints. Where state is absent or invalid, recovery must refuse resume.
- Exact source snapshots contain bytes; dependency lockfiles are included only when present in the source tree. Re-execution environment capture, retained dataset bytes, retention quotas and export policy need testing before replay is available.
- Initial statistical templates cover continuous metrics only. Other outcome types remain unsupported until their own preregistered methods and minimum-data rules are implemented.
- Five observations is only a floor. Confirmatory status requires a defensible pre-run variance/effect basis and practical threshold; the available local reports may not supply enough independent history.
- Hard memory enforcement depends on host OS capabilities. If a verified process-tree limit is unavailable, bounded mode must not run there.
- A digest verifies bytes but cannot recreate missing bytes. Replay depends on retained source/dependency artifacts and compatible hardware/runtime availability.
- External literature retrieval and novelty claims are optional and are not supplied by local experiment records.
- The initial review revisions above remain design requirements. Section 14 supersedes this table's former “not implemented” framing with the current code/test status, while keeping unpassed acceptance criteria explicit.

## 13. Scope boundaries

No CNN, model architecture or diagnostic-threshold changes are part of Phase 5. No UI/3D/Core/Demo work is needed. External literature is optional and will not be required for local experiments. The optimizer choice remains empirical; Random Search, Optuna and TaskMint cold stay first-class baselines. Full bounded autonomy is not considered safe until protocol validation, resource enforcement, crash recovery, append-only evidence and end-to-end audit tests pass.

## 14. Implementation status and release blockers

The table distinguishes implemented persistence/helper behavior from a complete operational lifecycle. A passing helper test is not evidence that workers, queue integration or protected evaluation work end to end.

| Claimed area | Concrete implementation | Tests actually present/run | Actual status |
| --- | --- | --- | --- |
| Session CRUD, owner scope, CAS and hashed event rows | `research/session.py::SessionRepository.create/get/list/events/transition`; `backend/phase5_schema.py::research_sessions/research_session_events`; routes in `backend/research_api.py::router`. | `tests/test_research_session.py::test_session_create_and_compare_and_set_transitions_are_audited`, `test_sessions_are_owner_scoped_and_event_log_is_immutable`, `test_phase5_session_api_requires_auth_and_creates_assisted_session`. Review run: included in 30 passed. | **Implemented for session records/API.** Not a complete execution lifecycle. `RUNNING` is deliberately rejected. |
| Evidence-guided next-action planner | `research/planner.py::AutonomousResearchPlanner.plan_next`; authenticated `GET /api/v1/research/sessions/{id}/plan`; `frontend/app/studio/research-sessions.tsx`. Decision records use the immutable `research_session_events` ledger. | `tests/test_research_session.py::test_planner_ranks_persisted_next_actions_and_records_idempotent_decision`, `test_planner_uses_existing_hypothesis_and_explains_protocol_blocker`; `frontend/tests/research-sessions.spec.ts` in the release browser run. | **Implemented as deterministic advisory planning only.** It ranks a small set of safe next actions from persisted state using fixed weights. It does not independently formulate a scientifically grounded hypothesis, create a valid executable protocol, dispatch a job or advance an autonomous cycle. |
| Hypothesis version records and status helper | `research/orchestrator.py::add_hypothesis/transition_hypothesis`; `research/hypotheses.py::evaluate_hypothesis_status`; hypothesis/event tables and immutability triggers in `backend/phase5_schema.py`. | `test_hypothesis_versions_immutable_and_gaps_reference_records`, `test_retries_do_not_count_as_replicates_and_raw_rows_cannot_confirm`, `test_forged_rows_cannot_create_a_supported_hypothesis`, and `test_interpretation_evidence_cannot_authorize_a_supported_hypothesis`. | **Partially implemented, fail-closed for conclusions.** Raw caller-provided rows now return `INCONCLUSIVE` or `INSUFFICIENT_DATA`; they cannot produce `SUPPORTED`. `transition_hypothesis()` accepts only statistical evidence for `INCONCLUSIVE`; conclusive statuses remain disabled because no validated confirmatory pipeline exists. |
| Protocol preflight | `research/design.py::validate_protocol`; `Orchestrator.create_experiment`; authenticated draft route in `backend/research_api.py`. | `tests/test_phase5_science.py::test_protocol_rejects_test_fields_and_missing_analysis_or_controls`. | **Partial.** It checks shape/allowlists, but does not resolve dataset manifests against actual split bytes. The repository's verified-variance filter requires evidence fields that `add_evidence(STATISTICAL_RESULT)` does not produce, so a normal protocol cannot supply a valid variance basis through the current API. No queue job is created. |
| Budget admission/accounting | `research/orchestrator.py::_reserve_db/reserve/reconcile/release_reservation/account_unknown_crash`; `research_sessions` and reservation schema. | `test_atomic_budget_admission_has_one_winner_under_concurrent_requests`, `test_actual_budget_overrun_is_recorded_and_requires_review`. | **Transactional helper only.** It is not wired to a live Phase 5 worker. No end-to-end dispatch/reconciliation test. |
| Replicate/attempt identities, leases and checkpoints | `Orchestrator.enqueue_replicates/claim_attempt/heartbeat/commit_checkpoint/finish_attempt/recover_attempt/retry_attempt`; corresponding tables in `backend/phase5_schema.py`. | `test_stale_worker_is_fenced_and_checkpoint_is_verified` manually sets lease expiry in SQLite; it does not launch or restart a worker. No test calls `heartbeat()`. | **Persistence primitives only.** Expired attempts are now fenced and quarantined; checkpoint bytes are checked but are not resumed. Retry fails closed because a caller Boolean is not a process-termination receipt. No worker calls these methods and no real Phase 5 subprocess crash/relaunch or heartbeat test exists. |
| Session cancellation | `SessionRepository.transition()` marks cancel requests; `Orchestrator.finish_attempt()` now rejects commits with `cancel_requested`; terminal transitions block both `LEASED` and `QUARANTINED` attempts. | `tests/test_phase5_orchestration.py::test_cancel_request_wins_over_a_later_attempt_result_commit`; `tests/test_research_session.py::test_cancellation_keeps_worker_reservation_until_acknowledged`. | **Database-level cancel-before-commit gate is tested.** No live worker acknowledgement or process-tree termination route exists; quarantined attempts intentionally keep cancellation/resources blocked. |
| Holdout fingerprint uniqueness | `backend/phase5_schema.py::research_holdout_reservations` has SQLite `holdout_key TEXT NOT NULL UNIQUE`; `Orchestrator.reserve_holdout()` also checks owner, session and experiment before idempotent replay. | `test_holdout_identity_is_global_and_unintegrated_evaluator_fails_closed`; `test_sealed_holdout_result_is_not_returned_to_another_owner_or_session`. | **Same-key uniqueness and owner/session isolation are tested.** The supplied key is still arbitrary and is not derived from verified dataset/split bytes; alternate representations of one partition are not detected. |
| One-use authorization | `reserve_holdout()` stores a token digest; `begin_holdout_evaluation()` now rejects all use while no isolated evaluator is integrated. | `test_holdout_identity_is_global_and_unintegrated_evaluator_fails_closed` confirms a live arbitrary PID cannot begin evaluation. | **Unavailable, fail-closed.** No token can authorize test access through the current Phase 5 path. |
| Sealed result/retry/audit | Sealed-result schema has immutable triggers; same-owner exact retries validate the stored result digest. `seal_holdout_evaluation()` now rejects publication without the evaluator. | `test_sealed_holdout_result_is_not_returned_to_another_owner_or_session` covers same-owner replay of a sealed fixture and rejects cross-owner reuse. | **Persistence only; no real sealed evaluation.** A database fixture does not prove evaluator isolation, result provenance, or that retries avoid a second test read. |
| Separate evaluator/selection isolation | No evaluator module, no `SelectionView`, no dispatch integration. Existing `research.runner.run_benchmark()` retains test arrays in `TaskData`. `begin_holdout_evaluation()` and `seal_holdout_evaluation()` fail closed. | `test_holdout_identity_is_global_and_unintegrated_evaluator_fails_closed` verifies a live unrelated PID cannot begin or seal evaluation. | **Not implemented; release blocker.** No Phase 5 code can expose test bytes through these entry points. |
| Windows/Linux process limits | `backend/process_limits.py::WindowsJob/launch_limited`; `workers/supervisor.py::execute_benchmark()` uses it only if `config.hard_memory_limit_bytes` is present. `BenchmarkConfig` in `backend/benchmarks.py` has `extra='forbid'` and no such field. | `tests/test_process_limits.py::test_windows_job_object_kills_worker_that_exceeds_hard_memory_limit` ran and passed a single allocating subprocess. `test_unconfigured_linux_cgroup_fails_closed` was skipped on Windows. | **Windows helper tested, not enabled by public benchmark config and not used by Phase 5.** No child-process inheritance/tree limit test. Linux cgroup v2 is not implemented; it always reports unavailable and fails closed. |
| Source/replay | `research/reproducibility.py::capture_source_snapshot/classify_replay`; owner storage methods in `Orchestrator`. | `test_dirty_source_snapshot_contains_reconstructable_bytes`, `test_replay_classification_refuses_changed_or_missing_inputs`. | **Snapshot/classification helpers only.** Test inspects manifest fields/bytes but does not restore a worktree; no dataset/dependency artifact replay, hardware classification test or exact rerun exists. |
| Statistical analysis | `research/validation.py::paired_t_required_sample_size/analyze_paired_continuous/analyze_independent_continuous/analyze_factorial_2x2/holm_adjust`; evidence builder in `Orchestrator.add_evidence()`; fail-closed helper in `research/hypotheses.py`. | Phase 5 science and orchestration tests cover toy analysis, Holm, forged row rejection, and evidence-kind gating. | **Not a complete inferential pipeline.** Conclusive hypothesis statuses are disabled. Power rationale is not linked to raw independent observations; the analysis utilities do not establish provenance or verified sampling units. No validated confirmatory conclusion is available. |
| Evidence integrity/reporting | `Orchestrator.add_evidence/evidence`; `research/session_reporting.py::session_report/export_session_report`; immutable evidence triggers. | No Phase 5 test for fabricated artifact/hash/hypothesis references or repeated report generation. | **Partial.** Stored row digest is checked on read and report reads saved rows, but artifact hashes and all typed references are not comprehensively validated; report immutability is untested. |
| Phase 4.1 compatibility | Existing uncommitted changes in `research/engine.py`, `research/intelligence.py`, `research/runner.py`; no Phase 5 dispatch changes these call sites. | Review run: `tests/test_research_intelligence.py` and `tests/test_phase4_evaluation.py` passed as part of 30 passed; `tests/test_benchmark.py` and `tests/test_benchmark_api.py` passed, 22 passed. | **Focused regression tests pass. Exact old behavior is not established.** The selector change adds family-level evidence fallback, seeded tie-breaking and variants, intentionally changing choices; there is no golden-output comparison to the prior implementation. |

### Implementation test record

- Current Phase 5 science/orchestration/session focused command: **24 passed** on Windows, with one Starlette deprecation warning.
- Full Python suite with system `torch`/`safetensors` exposed: **227 passed, 2 failed, 2 skipped**; the two transformer tests require optional `transformers`/`peft` packages and remain unverified.
- Frontend `npm run typecheck`: passed. Frontend `npm run build`: passed.
- Browser regression suite, including the planner UI: **22 passed, 2 skipped**. Platform browser suite: **12 passed**.
- No Phase 5 experiment dispatch or multi-experiment autonomous end-to-end test was run. No real Phase 5 process-tree crash/relaunch, evaluator isolation, or worker-heartbeat test exists.

### Release blockers

1. Extend the advisory planner into a complete autonomous research planner and integrate a real Phase 5 dispatcher through `Benchmarks`/`workers/benchmark.py`/`research.runner` without exposing test data to selection workers.
2. Implement and verify a restricted evaluator process; bind holdout identity to actual dataset/split bytes; prove same-candidate retry does not reread test data. The current evaluator entry points fail closed and cross-owner replay is rejected.
3. Integrate live worker PID/lease/heartbeat/fencing; prove process-tree termination with a supervisor receipt before retry/release; add real subprocess recovery tests. Cancellation-before-commit now rejects the result transaction, but no live worker race is tested.
4. Make Job Object/cgroup enforcement part of the supported Phase 5 dispatch configuration and test descendants. Linux cgroup v2 currently has no implementation.
5. Connect raw metric records to preregistered analyses; verify sampling units, variance source and calculated power; apply multiplicity; prevent helper-level supported/rejected outcomes without validated evidence.
6. Validate evidence/artifact/hypothesis references and test reports against tampering and ledger mutation.
7. Add actual source/data/dependency restoration/replay tests and hardware classification; current source test does not restore a worktree.

No Phase 5 release archive, commit or publication was made. The implementation work was isolated in a separate temporary worktree based on the current GitHub branch; the original checkout and its pre-existing changes remain untouched. Historical result files were not edited. Current local test totals above were recorded from Windows with Python 3.11; the two optional transformer tests could not run because `transformers` and `peft` are absent.
