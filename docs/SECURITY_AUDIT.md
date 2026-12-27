# Security audit — TaskMint 2.0

## Scope and trust boundaries

This audit covers the existing local account/API boundary and the legacy workspace migration. Browser requests, model JSON, CSV, resource IDs and account credentials are untrusted. The local operating-system administrator who can read or rewrite the SQLite database is outside the HTTP tenant boundary. Research benchmark endpoints require their own account-scoping checks when integrated.

Assets are passwords, session tokens, numeric model weights, datasets, run events, checkpoints, proof reports and repair history. The principal abuse cases are signing up first to take pre-account records, changing an ID to read another account's files, injecting code through model uploads, and replaying a session after logout or password change.

## Confirmed issue and repair

Previously, the first registration automatically claimed all unowned artifacts, runs and consumed holdouts. This was an insecure ownership decision: registration order cannot establish who owns old data. A new regression test failed against that behavior before the repair.

Registration now changes only the new account and session. Unowned rows remain quarantined in SQLite; no data is deleted. The local administrator explicitly selects an existing account with `python -m backend.ownership --db ... --email ...`. The default is a read-only preview. `--apply` requires the server's exclusive supervisor lock, creates a consistent SQLite backup, then atomically assigns unowned artifacts, runs and their holdout records. Checkpoints, reports, events and memory retain their run IDs. A durable assignment record prevents silent reassignment to another account; same-owner retries are idempotent. No ownership claim HTTP route exists. Mistyped database paths are rejected without creating a database.

Previously owned resources are not automatically reassigned. The operator must review any ownership established under an older installation; the software cannot infer the rightful owner from existing data alone. Backups must have the same local access restrictions as the working database.

## Automated evidence

`tests/test_auth.py` passed 8 tests after the repair. The RED run reproduced the unauthorized legacy claim and absence of the assignment mechanism (2 failed / 5 passed). The final run covers:

- Unauthenticated API rejection and protected page redirect; persistent session lookup, logout revocation, expiry and password rotation/race protection.
- CSRF and cross-origin rejection, Argon2id password storage and database-backed attempt limits.
- Two accounts cannot list each other's artifacts, runs or memory, modify another account's artifact, cancel its run, or use its model/dataset IDs in a new run.
- A valid completed report and checkpoint are downloadable by their owner, remain available after logout/login, and return 404 for a second account. This fixture supplements the older pending-run checks, which alone did not establish that a real file could not leak.
- Foreign model IDs cannot be used when importing a dataset; malformed traversal IDs cannot retrieve a report, and `/data/taskmint.sqlite3` is not a served path.
- A pickle/code payload is rejected by the numeric JSON upload route; model uploads do not deserialize arbitrary Python objects.
- First and later registrations cannot claim legacy rows. Explicit assignment preserves weights, datasets, completed proof, checkpoints, memory and consumed holdouts; the backup remains readable and passes SQLite integrity checking. A live supervisor and a different-owner retry prevent assignment.

## Controls retained

Benchmark release tests also confirm unauthenticated rejection, owner-scoped history/results/cancellation, cross-account rejection for JSON/CSV/PDF downloads, persistent history after logout/login, bounded configurations and an unavailable-CUDA preflight before queuing. Published study import copies only the bundled non-private recorded experiment after an explicit request; it does not transfer legacy user data.

Server-side account-scoped store access, parameterized SQL, opaque random tokens stored as hashes, HttpOnly/SameSite cookies, seven-day expiry, JSON-only credential endpoints, input size limits, trusted-host checks and bounded numeric model schemas remain in place. Production cookies require `TASKMINT_ENV=production` and HTTPS. The default binds to loopback. Account-owned content is stored as SQLite payloads, not user-selected filesystem paths; downloads authorize through the owning run.

## Limits

This is not a penetration-test certification. There is no arbitrary-code OS sandbox, email verification, password recovery, encrypted-at-rest database or production distributed rate limiter. Worker subprocesses run as the server's OS user. Public deployment requires HTTPS, correct proxy/hostname configuration and OS access controls. Resource bounds limit local work but do not establish a multi-user hostile-compute isolation boundary. Benchmark-specific tenancy and export tests must be included in the complete release verification.
