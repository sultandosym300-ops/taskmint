# TaskMint Phase 3.1 — storage reliability acceptance

## Scope and evidence

This pass adds a content-addressed `storage.AtomicArtifactStore`, read-only SQLite/storage inventory, real-filesystem fault tests, process-boundary crash recovery coverage, and a fixed TaskMint/Random Search/Optuna comparison inherited from Phase 3. Runtime data and historical experiment files were not changed. CNN work remains out of scope.

The filesystem tests use isolated temporary directories and temporary SQLite databases. They exercise partial writes, post-write corruption, missing objects, metadata/hash disagreement, rename failure, recovery of temporary/orphan objects, and multiprocess publication conflicts. The recovery code quarantines suspicious temporary/orphan files and reports the action; it does not remove prior confirmed objects. Publication manifests are switched only after the content object has been written, fsynced, reread, and hashed. Directory metadata fsync is best-effort and depends on platform/filesystem support.

## Acceptance matrix

| Criterion | Result | Evidence and limit |
|---|---|---|
| Partial artifact/checkpoint write | PASS, bounded | `tests/test_atomic_artifact_storage.py` verifies a short temporary write leaves the previous published content unchanged and recovery quarantines the incomplete file. |
| Corruption after write | PASS, bounded | Content hash and metadata checks report corruption; read rejects the item; no automatic replacement occurs. |
| Atomic manifest rename failure | PASS, injected filesystem boundary | Failure before `os.replace` leaves the previous manifest readable and reports the newly written object as an orphan. |
| Missing object / broken metadata reference | PASS | Consistency inventory reports missing/corrupt references without repairing or deleting them. |
| Recovery idempotency | PASS for isolated content-addressed store | Repeated recovery does not change already quarantined state or remove confirmed content. |
| Concurrent publication | PASS at storage/SQLite layer | Multiprocess identical replay is idempotent; conflicting payload publication is rejected; transaction-trigger failure rolls back the artifact pair. |
| Worker crash and service restart | PASS for one training interruption point | Real worker process killed after a durable checkpoint; a second process recovers the same DB as failed, with no report/candidate publication and baseline unchanged. |
| Proof-write crash / proof forgery matrix | FAIL / incomplete | Lineage and proof selection consistency are inventoried, but process termination at every proof write stage and proof-to-independent-result recomputation are not fully fault-injected. |
| Disk-full / permission denial / quota | FAIL / not exercised | No safe isolated quota-backed volume was available. Do not infer disk-full or ACL behavior from injected write/rename errors. |
| Power loss / directory durability | FAIL / not proven | Process termination is not equivalent to power loss. File `fsync` is used; directory `fsync` is best-effort; filesystem-specific durability is unproven. |
| Production integration of content-addressed store | FAIL / partial | The new store is tested as a standalone storage component. Existing SQLite artifact BLOB and world checkpoint paths have integrity checks but are not all migrated to this object-store protocol. |
| Full Python suite | PASS | **181 passed, 1 skipped** (two upstream Transformers warnings in prior full run). |
| Browser/platform suites | PASS, unchanged UI | Phase 3 run: browser **19 passed, 2 expected responsive skips**; platform suite **12 passed**. No frontend files changed in Phase 3.1. |

Phase 3.1 is **partially complete**, not a claim of power-loss-proof or fully integrated transactional storage.

## Storage inventory

`backend.storage_integrity.audit_storage(database, world_root=None)` opens SQLite read-only and reports SQLite integrity, artifact/version hashes, malformed metadata/reports/checkpoints, invalid states, orphan references, candidate lineage/proof-selection mismatches, and optional world checkpoint issues. It does not mutate data. It is an inspection function, not yet a user-facing service endpoint or automatic repair mechanism.

## Performance sample

`scripts/measure-storage-integrity.py` measured a warm temporary Windows SQLite database with 16 artifacts × 256 KiB, 12 samples, one warm-up:

| Operation | Median | Mean | p95 |
|---|---:|---:|---:|
| Read BLOBs, no checksum | 7.51 ms | 7.73 ms | 8.39 ms |
| Read + SHA-256 | 9.80 ms | 9.82 ms | 10.47 ms |
| Full read-only audit | 11.90 ms | 12.02 ms | 12.84 ms |

The incremental median for hashing was about 2.29 ms on this fixture. `tracemalloc` peak was about 4.20 MB; this excludes native SQLite and full process RSS. This is descriptive warm-cache evidence, not a before/after comparison of checkpoint writes, full recovery, disk usage under failure, or cold/power-loss behavior. Raw measurements are in `examples/phase3-storage/overhead.json`.

## Remaining work

- Exercise actual volume exhaustion and permission-denied cases on an isolated quota/ACL-capable filesystem.
- Kill processes at checkpoint write, proof write, object write, rename, metadata update, and immediately before/after commit, then validate each restart.
- Integrate the content-addressed storage protocol with existing production model/version storage before claiming a single transactional artifact system.
- Add proof material with independently recomputable metrics and bind it to candidate bytes and evaluation inputs, not only lineage digests.
- Measure checkpoint and recovery latency/space overhead on representative local workloads and record filesystem/platform details.
