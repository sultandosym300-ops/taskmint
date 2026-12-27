# Phase 3.2 — SQLite model publication crash evidence

## Storage path

Uploaded model and dataset payloads are SQLite BLOBs in `artifacts`, with a SHA-256 field in the same row. Repair versions are BLOBs in `autonomy_versions`, keyed by `(run, role)` and stored with their SHA-256. These model paths do not create per-model files, so they do not produce filesystem orphan files. World training checkpoints remain a separate filesystem path handled by `AtomicArtifactStore`.

## Publication invariant

`execute_job` now asks `publish_versions(..., finalize=True)` to validate the result and candidate lineage, insert the complete version set, attach version metadata to the result, set the run to `completed`, and save memory rows within one SQLite `BEGIN IMMEDIATE` transaction. The worker's subsequent `Benchmarks.finish` is conditional on `state='running'`; after successful finalization it makes no update. The versions API hides rows unless the run has a persisted completed result, so legacy orphaned version rows on failed/interrupted runs are not presented as published models.

## Process-boundary evidence

`tests/test_sqlite_publication_crash.py` uses an isolated temporary SQLite database and spawned OS processes.

| Fault point | Observed after process death and repeated recovery | Result |
|---|---|---|
| After first version row is inserted inside an uncommitted write transaction | SQLite integrity is `ok`; transaction rolls back; zero version rows; run is marked failed and remains failed on second recovery | PASS |
| After `publish_versions(finalize=True)` commits and before the child acknowledges completion | Run remains completed; accepted proof and lineage remain; exactly two version rows remain; repeated recovery creates no duplicate | PASS |

The focused command `pytest tests/test_sqlite_publication_crash.py` passed **2 tests**. The broader publication suite tests concurrent identical/conflicting publishers, transaction-trigger rollback, idempotent replay and refusal to publish a different artifact set.

## Limits

- Process termination validates SQLite transaction rollback/commit, not power-loss durability or storage-controller cache behavior.
- Proof object storage is the result JSON in SQLite, not a separately content-addressed filesystem object. Proof semantic correctness still depends on the trusted verifier that created it; this crash test checks transaction consistency and lineage binding, not independent recomputation of every proof metric.
- The legacy `artifacts` upload path already writes payload, metadata and hash in one SQLite row transaction. No migration to filesystem model storage was made.
- This evidence does not cover ENOSPC or ACL failures on a quota-backed filesystem. The current Windows environment has no safe isolated quota volume, and real permission-denied tests were not run.
