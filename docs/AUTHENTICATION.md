# Accounts and workspace ownership

TaskMint v1.1 adds Argon2id passwords, opaque revocable sessions, and server-side workspace isolation. Authentication endpoints live under /api/v1/auth. Session cookies are HttpOnly and SameSite=Lax. TASKMINT_ENV=production also sets Secure, so production access requires HTTPS. Set TASKMINT_ALLOWED_HOSTS to the actual public hostname when configuring a reverse proxy. The default launcher binds to loopback.

GET /auth/session returns the current user, session expiry and a session-bound CSRF token. Authenticated state-changing requests supply X-CSRF-Token. The browser keeps this token in memory and obtains it again after a reload. Login and registration require application/json and pass origin and cross-site request checks. The same checks protect the authenticated endpoints.

POST /auth/register creates an account, POST /auth/login rotates the browser session, POST /auth/logout revokes it, and POST /auth/password checks the current password, updates the Argon2id hash and revokes the account's earlier sessions. Sessions expire after seven days. SQLite stores token hashes, expiry times and hashed rate-limit keys. Login attempts are limited to 12 per client address over 15 minutes. Registration and password changes have their own limits.

## Existing local data

Migration version 2 adds ownership while preserving every existing artifact and run ID. Registration always creates an empty account workspace. Unassigned pre-account artifacts and runs remain in SQLite, inaccessible through account APIs, until the local administrator explicitly selects their owner. Artifacts, run lists, event logs, checkpoints, reports, Repair Memory and holdout consumption are scoped to the authenticated account. The worker derives its workspace owner from its claimed run.

To assign unowned legacy records, register the intended account first and stop the server. From the project root, preview the exact existing account and counts:

```powershell
& .\.venv\Scripts\python.exe -m backend.ownership --db data/taskmint.sqlite3 --email owner@example.org
```

After checking that account identity, run the same command with `--apply`. The command requires filesystem access to the database and the server's exclusive supervisor lock; no HTTP endpoint can claim ownership. It creates a consistent SQLite backup before changing ownership, assigns only previously unowned records, and records the selected account and backup path in `legacy_ownership_assignment`. Repeating for the same owner is idempotent. Selecting a different owner after assignment fails. The operator must keep the backup private because it contains the same local data and credential hashes as the original.

Previously assigned records are preserved. An installation that already ran the old first-account behavior needs an administrator to verify its existing owner; the new tool does not silently reassign those records or pretend to infer their rightful owner.

The migration is recorded in the migrations table and can be applied again safely. A pre-redesign SQLite backup was created in the workspace work directory before applying this change. The production database retains the existing local model and experiment records.

## Current scope

The service stores accounts on the selected local server. Email verification and password recovery need an email delivery service. These flows are pending. Worker subprocesses still execute the bounded numeric engine as the server's OS user. Separate OS-level sandboxes for arbitrary uploaded code remain a future architecture.
