# Phase 3.1 — storage reliability

## Implemented

- `storage.atomic.AtomicArtifactStore` writes content-addressed immutable objects, verifies SHA-256, and publishes metadata through an atomic manifest replacement. Exact retries are idempotent; conflicting content cannot replace an existing identifier.
- World checkpoint writes use a same-directory temporary file, flush and `fsync`, reread and hash verification, then `os.replace`. Existing checkpoint format and legacy loading remain supported.
- `backend.storage_integrity.audit_storage` provides a read-only report for SQLite integrity, stored BLOB hashes, checkpoint and candidate lineage references, malformed metadata, and optional world checkpoint files.
- Storage tests use isolated temporary filesystem paths and databases. They cover partial writes, corruption, missing objects, inconsistent metadata, failed manifest replacement, quarantine, concurrent DB publication, and a worker process killed during training followed by service restart.

## Acceptance snapshot

| Area | Result | Evidence / boundary |
| --- | --- | --- |
| Previous published model survives an incomplete temp write | PASS | Atomic storage temp-write test; previous checkpoint/object bytes remain unchanged. |
| Object and metadata hash checks | PASS | Post-write corruption and metadata-tamper tests reject reads; audit reports issues without repair. |
| Publication retry and conflict safety | PASS | Exact retry is idempotent; multiprocess conflicting publication is rejected; SQLite transaction failure rolls back the artifact pair. |
| Checkpoint resume integrity | PASS | World checkpoint seal is validated; missing/tampered checkpoint is rejected; legacy checkpoints remain readable. |
| Worker crash and service relaunch | PASS, one interruption point | Real worker process termination after a durable checkpoint; new service marks run failed, keeps checkpoint/events, and publishes no candidate. |
| Proof-stage crashes and every publication boundary | INCOMPLETE | No complete process-kill matrix at each proof, metadata, rename, or before/after commit boundary. |
| Disk-full and ACL denial | NOT TESTED | No safe isolated quota/ACL filesystem was available. Injected write errors do not prove these OS failure modes. |
| Power-loss durability | NOT PROVEN | File `fsync` is used; directory `fsync` is best-effort. Rename and persistence semantics depend on OS/filesystem. |
| One transactional object store across all production artifacts | PARTIAL | The new content-addressed utility is tested; world checkpoint writes use the atomic writer. SQLite model/version storage remains separately transactional and is not migrated to the object-store protocol. |
| CNN expansion | NOT STARTED | Kept out of scope. |

The full detailed matrix and measured storage overhead are in [PHASE3_1_STORAGE_ACCEPTANCE.md](PHASE3_1_STORAGE_ACCEPTANCE.md). Phase 3.1 remains partial until the filesystem- and proof-stage gaps above have safe, direct tests.
