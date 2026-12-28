# ADR-0001: Independent holdout evaluator

- **Status:** chosen; implementation is partial and security acceptance is pending
- **Date:** 2026-11-17

## Decision

Deploy the holdout evaluator as a Linux service under a dedicated unprivileged UID (10003). Protect its holdout and SQLite storage with owner-only filesystem permissions. Keep IPC bound to loopback for local deployment; require HTTPS and caller allowlisting for remote deployment. Authorize one fixed attempt, dataset/split, protocol, artifact digest, and purpose with a short-lived one-use capability. Selection workers never receive that capability or the evaluator storage path.

## Alternatives considered

| Option | Advantages | Costs and constraints |
| --- | --- | --- |
| Linux service | Containerized deployment; real UID tests can run in Linux CI; filesystem permissions provide the data boundary | Requires Docker/Linux deployment; this Windows host has neither Docker nor a WSL distribution |
| Windows service | Native NTFS ACLs; avoids a Linux host for local service | Requires privileged service installation and dedicated service identity; no safe second-identity test was available in this environment |

Linux was selected because a reproducible isolated CI runner can execute real process-level access tests. The current host cannot verify those tests; this ADR and implementation are not evidence that the acceptance gate passed.

## Consequences

The evaluator supports only the JSON `taskmint.benchmark-mlp/1` checkpoint format. It does not execute uploaded code or deserialize pickle. It stores raw holdout arrays and returns aggregate metrics only. The current benchmark worker still performs selection and held-out evaluation in one process; the independent service is not integrated into benchmark or Phase 5 dispatch. Dispatch must remain fail-closed until the Linux UID tests and a separated end-to-end benchmark pass.

The design does not defend against host root, evaluator UID compromise, or trusted-controller compromise. Linux cgroups are resource controls only and are not used as the confidentiality boundary.
