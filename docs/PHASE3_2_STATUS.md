# Phase 3.2 — final status

**Status: PARTIALLY COMPLETED.** No CNN or other architecture work was started.

## Evidence

- Source Python suite: 186 passed, 1 skipped, 2 upstream Transformers deprecation warnings.
- Storage and world focused suite: 20 passed before the final journal recovery test; the atomic-store suite is now 9 passed.
- SQLite publication crash suite: 2 passed. A killed transaction rolls back to failed/no visible versions; a kill after commit preserves the completed proof and exactly two versions through repeated recovery.
- Browser release and platform suites (run during Phase 3.1, UI unchanged in Phase 3.2): 19 passed, 2 expected responsive skips; platform 12 passed. They should be rerun before final release if package environment permits.
- Data preservation: 90/90 runtime data files match the pre-overhaul backup by name; 89 non-database files match byte-for-byte. Both source and backup SQLite databases pass `integrity_check` and have matching artifact/run/research/world counters.

## Acceptance matrix

| Requirement | Status | Evidence / boundary |
| --- | --- | --- |
| SQLite pre-commit crash | PASS | Real spawned writer killed inside transaction; rollback, repeated recovery, no versions. |
| SQLite post-commit pre-ack crash | PASS | Real spawned writer killed after commit; proof/result/versions remain complete after repeated recovery. |
| Artifact manifest replace then crash | PASS, one boundary | Real subprocess killed after `os.replace`; recovery verifies manifest/object/hash and clears matching journal idempotently. |
| Concurrent SQLite publication | PASS | Multiprocess same/conflicting publication tests; transaction rollback and idempotency tests. |
| Partial temp write / corrupt object / missing object / replace failure | PASS, injected file operations | Isolated temporary filesystem tests preserve previous publication and report incomplete state. |
| All world checkpoint/proof/publication crash points | PARTIAL | No full process-kill matrix for each stage. Proof is stored with result in SQLite; semantic proof recomputation is not performed by audit. |
| ENOSPC | NOT TESTED | No safe quota-backed volume was available; no real disk was filled. |
| Real ACL denial | NOT TESTED | Windows permission behavior was not safely provisioned in an isolated account/directory. |
| Power-loss durability | NOT PROVEN | File fsync exercised; directory fsync is best-effort. Process kill is not equivalent to power loss. |
| Model storage / SQLite consistency | PASS for transaction boundaries | Model/version payloads are SQLite BLOBs; no per-model orphan files. Result/proof and versions finalize atomically. |
| Read-only consistency audit | PASS | Detects DB/blob/hash/state/reference inconsistencies without modifying data. |
| Full Python suite | PASS | 186 passed, 1 skipped. |
| Browser / platform | PASS in Phase 3.1 | 19 passed, 2 expected skips; platform 12 passed. UI was unchanged in 3.2. |

## Storage performance

Phase 3.1 warm temporary SQLite fixture (16 × 256 KiB, 12 samples): median read 7.51 ms, read + SHA-256 9.80 ms, full audit 11.90 ms, Python tracemalloc peak 4.20 MB. Phase 3.2 did not repeat the benchmark under an identical documented environment after recovery changes; no before/after performance improvement is claimed. These numbers do not measure write latency, recovery latency, native RSS, power loss, or large production stores.

## Remaining limits

The content-addressed filesystem store is integrated with world checkpoint writing, not all model/proof persistence. SQLite is the source of truth for model and proof result BLOBs. Journal recovery does not auto-publish from untrusted pending state. Full power-loss, ENOSPC, ACL, and every proof/checkpoint crash boundary remain untested. Phase 3.2 is therefore not certified as universally crash-safe.

Details: [crash boundary report](PHASE3_2_CRASH_BOUNDARY.md), [SQLite publication report](PHASE3_2_SQLITE_PUBLICATION.md), [Phase 3.1 storage report](PHASE3_1_STORAGE_ACCEPTANCE.md).
