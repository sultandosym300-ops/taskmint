# Phase 3 — Compute reliability

## Current behavior

General benchmark jobs run in a supervised child process with wall-clock, CPU, resident-memory and child-process checks; cancellation/service shutdown terminates the process family and marks the run failed. Uploaded repair uses cooperative time checks inside the worker plus the outer process supervisor. These controls reduce runaway work but are not an OS-level resource sandbox.

World training remains a single in-process service worker, not the same process-family isolation as benchmark jobs. Checkpoints are written through a temporary file and rename. World checkpoints now carry a canonical SHA-256 digest and recovery rejects malformed, incomplete, missing, or digest-mismatched files before loading policy/RNG state. The API checkpoint read uses the same validator. World tests exercise tampering and deletion.

## Limits

The digest detects corruption when the seal is not recomputed; it is not a keyed authenticity guarantee. A crash while writing the temporary file, filesystem durability across power loss, and overlapping world-worker races are not fully fault-injected. Live sessions/world training have no hard per-job RSS/CPU process isolation. Cancellation is cooperative in this path and can only be bounded at existing checks. Do not claim universal hard isolation or crash-proof recovery.
