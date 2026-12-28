# Phase 5 independent evaluator: deployment and status

## Decision

See [ADR-0001](adr/ADR-0001-independent-evaluator.md) for the recorded decision and its consequences.

Use a Linux service in a dedicated container and UID (`taskmint-evaluator`, UID 10003). The current TaskMint desktop process is Windows, but this host has no Docker engine and no WSL distribution. The evaluator can therefore deploy independently on a Linux host or CI runner. Windows services would require privileged account/service installation and NTFS ACL verification on the developer host, which is not available here.

| Concern | Linux service | Windows service |
| --- | --- | --- |
| Data boundary | Dedicated UID and mode-0700 storage; container adds read-only root, dropped capabilities, and no-new-privileges | Dedicated service SID/account and NTFS ACLs |
| IPC | Loopback-only HTTP in local compose; HTTPS required for remote deployment; one-use scoped bearer capability | Named pipe or loopback HTTPS plus ACL and service identity |
| Implementation | Container image and Linux process tests are repeatable in CI | Requires elevated service installation and a second Windows identity |
| Verification here | Not runnable: Docker and WSL distro unavailable | Not runnable without privileged service installation |
| Portability | Deployable on Linux Docker hosts and Linux CI; Windows client can call loopback/HTTPS | Native to Windows but deployment is tied to Windows service administration |

The Linux option is chosen because the evaluator and real UID-level denial checks can run in an isolated Linux CI runner. This checkout has not run that CI job yet; the security boundary is not accepted until it passes.

## Deployment

1. Install Docker Engine and the Compose plugin on a Linux host. Run `sudo sh scripts/setup-evaluator-storage.sh` (the only privileged storage setup). It creates `/var/lib/taskmint-evaluator` owned by UID/GID 10003 with mode 0700.
2. Configure a private controller credential of at least 32 characters as `TASKMINT_EVALUATOR_CONTROLLER_TOKEN` for the trusted controller and evaluator service. Do not place it in selection-worker settings, job records, or source control. Compose refuses to start without the variable.
3. Start from the repository root: `docker compose -f evaluator/compose.yaml up --build -d`.
4. Check `curl http://127.0.0.1:8781/health`. The port binds only to loopback. Remote use must be placed behind a TLS endpoint with caller allowlisting; do not publish the container port directly.
5. Trusted controller code can provision a holdout with `EvaluatorClient.provision_holdout` (`POST /v1/admin/holdouts`) and issue a narrowly scoped, one-use grant with `EvaluatorClient.create_grant` (`POST /v1/admin/grants`). Both endpoints require the controller credential and write/read only evaluator-owned storage. The legacy `evaluator.admin add-holdout` and `grant` commands remain available for manual provisioning and isolated tests. The grant API returns the one-use token only to the authenticated caller; keep it in controller memory and pass it only to `EvaluatorClient.evaluate`.
6. Stop with `docker compose -f evaluator/compose.yaml down`. The bind-mounted protected data and sealed evaluation ledger remain available for restart.

The protected `.npz` format contains `x`, `y`, and a JSON `meta` scalar with `dataset_id`, `dataset_sha256`, `task`, `classes`, `target_mean`, and `target_scale`. The evaluator computes the split identity on receipt, atomically publishes the file without overwrite, then verifies the stored bytes. The dataset digest is checked against the separately authorized request and included in split identity. Both controller endpoints run inside the evaluator service under UID 10003; the selection identity must not be in that UID's group or have host root access.

The API accepts one explicitly shaped MLP checkpoint format (`taskmint.benchmark-mlp/1`). It verifies exact authorization scope, artifact digest, dataset/split digest, model dimensions, numeric finiteness, request expiry, cancellation state, and one-use status. Results contain only task and aggregate metrics. An identical retry after sealing returns the hash-verified stored result with `replayed=true`; it does not reopen holdout data or execute prediction again. A conflicting request for a consumed capability is rejected. A separate scoped status read also returns the hash-verified sealed result.

## CI security gate

`.github/workflows/evaluator-linux.yml` has separate `uid-boundary` and `full-python-suite` jobs. The UID job creates three distinct OS identities (evaluator UID 10003, controller UID 10001, selection UID 10002) on Ubuntu and runs `tests/evaluator_boundary/test_linux_process_boundary.py` plus `tests/test_evaluator_crash_recovery.py`. A real controller process now requests a grant through the authenticated service API; a selection process attempts the same request without controller credentials and is rejected. The tests also attempt to list, read, copy, and modify protected files, read the controller capability, and call evaluation without authorization. They exercise authorized evaluation, forged dataset/split/session/protocol/artifact requests, duplicate use, cancellation, and result-only retrieval. The crash test kills a real evaluator process while a transaction contains an uncommitted evaluation, verifies restart exposes no partial result, retries the durable request, and checks the sealed result is written once. The full Python job installs `requirements.txt` plus `requirements-deep.txt` before running the entire suite. The workflow is a required deployment gate. A push enables the secure dispatch path in code, but the feature is not deployment-certified until both jobs pass on the pushed commit.

## Current integration boundary

The default research benchmark path now uses `backend.independent_benchmark.IndependentBenchmarkController`: it stages selection-only bundles, runs `workers/benchmark.py` in a network-disabled, read-only-root Docker container as UID 10002, verifies candidate digests, requests evaluator grants, checks authenticated evaluator identities, and returns a result only after all candidates are evaluated. `research.runner.run_benchmark` is a fail-closed compatibility guard; selection-only training is exposed as `run_selection_benchmark`. Specialized autonomy/platform10/worlds10/repair3 protocols are routed to `workers/specialized.py` and are outside the independent research-benchmark guarantee.

The controller requires Linux UID 10001 with access to the Docker daemon. The controller provides a single writable output mount inside a controller-private temporary directory. The evaluator runs under UID 10003 and the selection worker under UID 10002. The Linux integration test invokes the production supervisor as UID 10001 and exercises the selection container and evaluator service under their separate identities. Windows and other identities fail closed with no result. Do not treat this implementation as deployment-certified until the pushed Linux UID-boundary and complete Python CI jobs pass.

The service's one-use capability is an authorization credential. It must be delivered only to the trusted controller and never to a selection worker. Local development use is loopback-only; remote IPC must use HTTPS. This implementation does not claim protection against Linux host root, evaluator UID compromise, or a controller compromise.
