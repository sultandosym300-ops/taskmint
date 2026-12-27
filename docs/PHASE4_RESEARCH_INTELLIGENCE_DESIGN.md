# Phase 4 — Research Intelligence design

## Baseline and current architecture

Baseline is local commit `32d7310` (`codex/final-platform`); the remote snapshot is `5fa3c4a`. The local and remote histories are separate: the local branch contains the source tree and user-local ignored data, while the remote branch is a clean runtime snapshot. A verified Git bundle is stored beside the project as `TaskMint-phase4-prework.bundle`. No dirty source changes were present at start.

The benchmark path is `backend/benchmarks.py` → `workers/benchmark.py` → `research.runner.run_benchmark` → `research.engine.select` → persisted JSON result and `research_memory` rows. `select` receives selection partitions without test arrays; final test evaluation occurs only after all method selections. Search methods include TaskMint variants, seeded random search, and Optuna. Runs have bounded trials, epochs, seconds, and queue limits. Result storage is owner-scoped SQLite. Phase 3 storage/recovery remains partial: ENOSPC, ACL and power loss are unverified.

Current reusable intelligence is limited: `rank_candidates` is a transparent finite heuristic using diagnostic signals, prior repair cases and current-run validation gains. The benchmark memory stores trial-level repair examples, but there is no formal hypothesis lifecycle, experiment-to-experiment decision record, uncertainty-aware next-trial acquisition, duplicate decision audit, or measured sequential decision value. The Phase 3 fair-search report found no statistically resolved difference among TaskMint cold search, random search and Optuna on the fixed small protocol.

## Phase 4 scope

Build a deterministic, budget-bounded decision layer over the existing finite research parameter space. Do not add model architectures, alter diagnostics thresholds, access test data during selection, or change historical result rows. A first slice should be pure Python and independently testable before integration with the current runner.

Proposed modules/interfaces:

- `research/intelligence.py`: typed hypothesis/result records, evidence aggregation, contradiction detection, confidence state, duplicate detection, candidate ranking, stopping rules, deterministic decision explanation.
- `research/decision_store.py` (or existing SQLite event extension): immutable decision audit records keyed by experiment/run and sequence. Persist the memory snapshot digest, available hypotheses and candidates, scores/costs, chosen action, rejected alternatives and post-result update. No overwrite of prior decisions.
- Runner integration: only the selection callback and validation evidence are provided. Test metrics are unavailable to the decision layer. The layer proposes among existing allowlisted parameter combinations; the existing validation selection and independent test proof remain unchanged.

Hypotheses must be explicit, falsifiable, tied to an eligible change and metric. Evidence confidence comes from repeated independent seeds/evaluations and uncertainty intervals; one successful trial cannot yield `SUPPORTED`. Use `NOT_TESTED`, `INCONCLUSIVE`, `SUPPORTED`, `REJECTED`, and `CONFLICTING_EVIDENCE` as descriptive states, with minimum replication and uncertainty criteria predeclared.

## Selection method decision

Compare low-complexity candidates: uniform random (baseline), fixed heuristic (current TaskMint), validation-based expected improvement, upper confidence bound and an information-value term. Avoid Bayesian optimization in the first slice: the existing space is small/discrete and evaluation budget is tiny; adding a probabilistic surrogate would increase modeling assumptions without a proven gain. Use a deterministic cost-aware UCB-style score over validation observations, with an explicit exploration/information bonus for under-observed candidates, duplicate exclusion, and a bounded cost penalty. Candidate score and alternatives must be fully recorded. If remaining budget is zero, stop; with one trial, select deterministically and label uncertainty. Never use test outcomes as a decision input.

## Adaptive strategy and interpretation

After each trial, update only validation evidence, measured cost, completion/failure status and seed. Detect repeated parameter keys and diminishing validation gains. Preserve contradictions rather than averaging them away into an unsupported cause. Result interpretation is structured: observation, supported interpretation, evidence IDs, alternatives, limitations, next discriminating experiment. No LLM text is evidence.

## Evaluation protocol

Keep the previous Phase 3 report immutable. A new predeclared run compares current TaskMint cold, random, Optuna, and the proposed research-intelligence strategy on the same three datasets, split-generation seeds, baseline initialization, admissible search space, four evaluation slots, epoch cap, wall/CPU limits and validation-only selection. Use the existing final test only after all decisions are frozen. Report paired seed-level differences, uncertainty intervals, Holm correction, costs, failures, stability and seed-conditional limitations. Add separate offline decision-quality measurements (duplicate avoidance, calibration of evidence state, and information gained about competing parameter-family hypotheses); do not call these model-quality improvements. If the new decision strategy has not been implemented and measured before the report, record it as NOT EVALUATED rather than reinterpreting prior results.

## Success criteria

1. TDD coverage for hypotheses, memory integrity, contradiction/uncertainty, candidate selection, budget stops, duplicate detection and deterministic replay.
2. An end-to-end path stores an immutable decision trail tied to real run/trial evidence and produces an explainable next experiment.
3. Selection interface cannot receive final-test arrays/labels/results.
4. Repeated seeds are required for supported/rejected claims; one trial stays inconclusive.
5. Equal-budget evaluation has complete rows and reproducible seed/config manifests.
6. No claim of superiority unless corrected paired evidence supports it; practical effect size and cost are also reported.
7. Full Python, browser and platform suites pass; release ZIP excludes private `data/` and corresponds to the pushed clean snapshot.

## Test and rollout plan

First add unit tests for the pure decision API and demonstrate red failures. Then integrate the runner with immutable, deterministic decision events and transactionally persist them with run outcomes. Add API-level tests using an isolated temporary database. Run the fixed comparative protocol without changing its search space or selecting on final test. Measure decision latency/memory on fixed histories. Run all suites, build ZIP, and publish a clean snapshot as an ordinary fast-forward based on the exact current remote head. Preserve all previous reports.

## Known risks

Research history has repeated measures across seeds and datasets; seed-conditional intervals are not independent population evidence. The exact TaskMint heuristic is adaptive on validation and can overfit it. Stored hypotheses remain scoped to a declared dataset/task/config and cannot establish causality. Runtime cancellation/checkpoint fault guarantees remain incomplete. Any confidence score is descriptive unless calibrated on independent history.
