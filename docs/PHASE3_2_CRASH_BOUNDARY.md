# Phase 3.2 — atomic publication crash boundary

## Reproduced fault and fix

`test_process_crash_after_manifest_replace_recovers_pending_journal_idempotently` starts a separate publisher process against an isolated temporary directory. A synchronization event pauses it immediately after the manifest's real `os.replace` returns and before `publish()` verifies the published object and removes the pending journal. The parent terminates the child process, then opens a new `AtomicArtifactStore` instance on the same files.

The initial test failed: the candidate manifest and object were readable, but `recover()` left the corresponding pending journal, so the inventory continued to report an incomplete publication.

Recovery now removes a pending journal only when all of these checks pass:

1. The journal is valid JSON with the expected format and candidate key.
2. The published manifest exactly equals the manifest recorded in that journal.
3. The normal read path verifies the manifest, metadata/lineage hashes, referenced object and payload SHA-256.

If any check fails, the journal remains for inspection. Recovery never publishes from a journal. The new test confirms the old baseline and newly committed candidate are both readable, the pending journal is cleared after verified recovery, and a second recovery makes no further changes.

Focused evidence: `python -m pytest -q tests/test_atomic_artifact_storage.py` — **9 passed** on Windows with the default temporary filesystem.

## Crash matrix status

| Boundary | Evidence | Result / limit |
|---|---|---|
| Partial object write before manifest | Existing real temporary-file failure test; recovery quarantines the temporary file | Previous publication stays readable; incomplete journal remains because no manifest committed. |
| Failure before manifest `os.replace` | Existing injected replace failure test | Previous publication stays readable; unreferenced object is reported. This is an exception at the boundary, not a killed process. |
| Process death immediately after manifest `os.replace`, before normal confirmation/journal cleanup | New synchronized subprocess test | Candidate is already atomically visible and hash-verifiable; recovery verifies it and clears only the matching journal. Repeated recovery is idempotent. |
| Process death during temp write, after file fsync, after object hash, during object replace, proof write, DB metadata commit, or immediately after commit | Not covered by this test | Do not infer results for these boundaries. |
| ENOSPC, ACL denial, power loss | Not tested | Platform/volume restrictions remain; no system disk was filled and no power-loss claim is made. |

This tests process termination and restart, not power-loss durability. The underlying filesystem may acknowledge writes differently across devices; directory fsync remains best-effort in this implementation.
