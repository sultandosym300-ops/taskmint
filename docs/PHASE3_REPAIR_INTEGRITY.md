# Phase 3 — Repair integrity

## Implemented and exercised

Uploaded numeric repair now gives the strategy engine a cloned baseline. The retained baseline is fingerprinted before search and checked again before and after independent proof. The strategy returns a lineage record binding its baseline adapter hash to the selected serialized checkpoint; every trial reports its parent baseline and candidate checkpoint digest. The release result records source payload, baseline adapter, selected candidate, and packaged artifact hashes, plus whether baseline or candidate was selected. A lineage mismatch raises an error before proof or persistence.

Adversarial coverage in `tests/test_autonomy.py` mutates the strategy's private baseline copy and verifies the retained baseline remains unchanged, and submits a false parent digest and expects rejection. Existing tests cover safe checkpoint parsing, proof rejection/selection semantics, same initial checkpoint across arms, and separation of validation from test-label selection. The focused suite was reported as 21 passed.

## Limits

SHA-256 lineage is an integrity check, not a signature: an actor able to rewrite both data and digest can forge it. Uploaded model training history remains owner supplied. This pass did not add a process-crash/restart end-to-end test for uploaded repair, concurrent database write race test, or injected artifact-write failure test. Do not claim those paths are fully proven.
