# TaskMint 3.0 — pre-change research audit

Audit date: 2026-11-18. Baseline repository: `bb56de7`. This audit was written before TaskMint 3.0 source changes. It examines the existing application and the unchanged 90-row primary and 75-row exploratory studies. All ranking checks below were read-only calls against existing functions and saved records; no benchmark was retuned and no model was trained for this audit.

## Baseline verification and preservation

The parent session reran the existing suite: **43 Python tests passed; 16 browser scenarios passed**, with two previously declared duplicate isolation scenarios skipped on tablet/mobile. A separate read-only collection confirmed 43 Python cases. The browser suite consists of six definitions across three viewports, with isolation executed once, hence 16 executed scenarios rather than 18.

The working SQLite backup is `work/before-taskmint3.sqlite3` in the surrounding workspace. The baseline working database contains six artifacts, three runs, zero users, zero research jobs and zero research-memory rows. Those counts do not authorize deletion or assignment. Existing artifact IDs, payloads, reports and unassigned ownership must remain intact. The historical studies in `examples/research-benchmark` and `examples/research-followup` are evidence files and must remain unchanged.

Applicable instructions were checked from the global `AGENTS.md`, the existing product/design/research documentation and installed Agent Skills workflows for planning, incremental implementation, TDD, API boundaries, security and scientific scrutiny. The global frontend instruction requires preserving the incumbent visual identity for refinement. TaskMint 3.0 therefore extends the research interface rather than replacing the website.

## What the current architecture actually executes

| Component | Executable behavior | Missing scientific capability |
| --- | --- | --- |
| Model Inspector | Bounded finite numeric JSON MLP validation; supported sklearn export preserves predictions. | No universal architecture importer. The older upload format is binary/scalar with at most 24 inputs; the independent benchmark supports the three packaged datasets separately. |
| Failure Detective | Real regression/classification metrics, residual/calibration summaries and exploratory slices. The benchmark's diagnostic pattern is `global_error` or a first-feature `slice_gap`. | No validated classifier of label noise, missing information, distribution-shift subtype, optimization failure, under/overfitting or leakage provenance. A slice association is not an underlying cause. |
| Experiment Brain | `research/engine.py` ranks a finite domain of rates, decay, batches, weighting, sample selection and calibration. Observed validation gains update family scores; early stopping and bounded work execute. | Hand-authored heuristic, not a learned repair scientist. Hypotheses are generic claims; there are no isolated diagnostic interventions establishing a specific failure mechanism. |
| Training Engine | Real incremental sklearn MLP training; each trial copies the common checkpoint and resets Adam moments. An optional PyTorch adapter exists with CPU equivalence/smoke coverage and explicit missing-CUDA rejection. | The published studies used CPU only. Available GPU hardware or adapter code does not establish measured GPU acceleration. Architecture search was deliberately excluded from the original fair comparison. |
| Repair Memory | Authenticated owner-scoped persistence; frozen snapshot; other-dataset validation-only retrieval; an exact-parameter recommendation bonus reaches the actual ranking call. | Weak context representation, narrow donors and no evidence that the original primary memory improved quality. Detailed mechanism findings are below. |
| Proof Engine | Test arrays are outside the selection data object. All selected methods for a task are frozen before held-out evaluation. Paired baseline proof, descriptive seed intervals, group checks and JSON/CSV/PDF exports execute. | Conditional small-data intervals do not establish general superiority, diagnosis correctness or causal explanations. Seed contrasts are exploratory and reuse observations. |
| Agent Lab | Shop/dispatch actions, guards, traces and a hand-authored rule transfer test on generated paired scenarios. | Not learned general agent transfer and not evidence for clinical/chemical label invariance. |
| Research Benchmark and Studio | Real jobs, bounded configuration, queue/cancel/recovery, actual events, comparisons, hypotheses, memory views and exports inside the five-tab Studio. | No TaskMint 3.0 controlled-defect benchmark or diagnosis-accuracy view yet. Published-study import is explicitly labeled recorded evidence, not new execution. |
| Authentication and storage | Argon2id, revocable opaque sessions, CSRF/origin checks, ID validation, account-scoped resources and numeric-only uploads. Explicit local administrator ownership assignment replaced first-registration inheritance. | Arbitrary-code OS isolation, email verification/recovery and production hostile-compute isolation are absent. New research routes must preserve the same tenant boundary. |

The older `experiments/pipeline.py` repair workflow remains distinct from the equal-checkpoint `research/` benchmark. Its fresh refits can change hidden width; its results must not be silently merged into the fixed-architecture comparative study.

## Why Repair Memory did not change the primary results

### Actual code path

`run_benchmark()` constructs donor cases before target evaluation and freezes incoming history plus those donors. `select()` calls `similar_cases()`, retains its output for Full/Explore and passes it into `rank_candidates()` on each trial. This is the decision-critical path, not a decorative UI-only lookup.

Retrieval excludes the target dataset name and fingerprint and requires the same broad task type. Similarity is `1 / (1 + distance)`, where distance is the absolute log ratio of feature counts plus the absolute log ratio of training rows, plus 0.5 for a different diagnostic pattern. For a candidate, **only a case with exactly equal serialized hyperparameters contributes**:

`1.5 × similarity × tanh(4 × validation_gain / abs(initial_validation_loss))`.

The pre-existing score also contains fixed rate preferences, batch/decay preferences, a targeting adjustment from the two diagnostic patterns, a calibration preference, family updates from current trials and an estimated sample/batch cost penalty. The memory contribution is therefore additive to an already decisive hand-authored prior.

### Primary study: reconstructing every decision

The primary report contains twelve donor cases: four Diabetes, four Cancer and four Wine. Diabetes has no other regression dataset and therefore **zero eligible donors**. Each classification target retrieves four cases from the other classification dataset; its own dataset is excluded across all seeds.

The audit reconstructed each of the 60 Full next-trial decisions using the saved trial prefix and diagnostic record. For the same remaining candidates, data and history, it called the current ranking function once with the actual eligible frozen donors and once with an empty donor list. It also checked the memory-enabled choice against the recorded trial parameters.

| Read-only mechanism check | Observed result |
| --- | ---: |
| Recorded Full decisions reconstructed | 60 |
| Reconstructed choices differing from actual logs | 0 |
| Next choices changed by the actual donor snapshot | **0 / 60** |
| Complete primary Full trial sequences differing from cold | **0 / 15 tasks** |
| Final Full test losses differing from cold | **0 / 15 tasks** |
| Classification decisions where the chosen candidate received a nonzero memory bonus | **22 / 40** |
| Diabetes decisions with eligible donor history | **0 / 20** |

The nonzero chosen-candidate bonus ranged from **0.426243 to 0.499046**. Classification similarity was approximately 0.333015 for a matching pattern and 0.285481 for a mismatch. The other eighteen classification decisions selected configurations without an exact donor match. Thus memory changed numeric scores, but never changed the next action in the primary experiment.

The eight classification donor cases all used learning rate `.003`, decay `.02` and uniform weighting; variations were batch size, calibration and sample fraction. They were generated by the same cold heuristic whose strong prior already favored this neighborhood. The history reinforced its existing choices rather than supplying a sufficiently diverse alternative. This is visible in the logs, not a speculative explanation selected in advance.

For example, Cancer seed 11 trial 1 had a no-memory score of **2.831697** and a memory addition of **0.498552** for its already highest-ranked candidate: rate `.003`, decay `.02`, batch 64, uniform full data, calibration enabled. The base lead over the second candidate was 0.2. The donor reward therefore strengthened the winner. At trial 4 the base lead was only 0.009160, but the corresponding donor contribution still reinforced the same winner. The mechanism's lack of action change is not explained merely by bonuses always being too small.

### Follow-up: actual history already changes some decisions

The prior 75-row exploratory study did not include a cold arm. Nevertheless the same read-only, fixed-prefix comparison can test whether its actual donor history changes the next action. It reconstructed all 60 Full decisions with **zero mismatches** and found **six choices changed by memory**:

- Cancer seeds 151 and 181, trial 4: without donor history, balanced weighting with decay `.02` ranked first; actual memory selected a uniform 75% subset with decay `.0001`.
- Wine seeds 131 and 181, trials 1 and 3: actual memory preferred a 75% subset over the corresponding full-data setting.

Thirty-six of forty classification choices received a nonzero donor bonus. This refutes the claim that the existing mechanism is never capable of affecting the critical choice. These six fixed-prefix counterfactuals are **mechanism evidence only**: later history could diverge in a fully rerun cold search, and the follow-up lacks the matched cold outcomes required to estimate final quality benefit.

### Controlled counterexample, not a benchmark result

A separate read-only sanity control held Cancer seed 11 data, diagnostics, seed and remaining candidates fixed, and supplied one clearly artificial history case supporting a `.0005`-rate candidate with similarity 1 and normalized validation gain 1. Its additive bonus was **1.498994**, and the first-ranked action switched from `.003` to `.0005`. This was not persisted, trained or inserted into either study. It demonstrates reachability of the ranking effect, not useful transfer or a manufactured benchmark win.

### Mechanism conclusion

The primary identity is explained by a combination of zero regression donors, four homogeneous cross-dataset classification cases, exact-parameter-only reward, coarse relevance and reinforcement of the existing heuristic's preferred actions. Memory is neither unused nor universally inert. The small number of independent donor tasks limits the scientific power to estimate usefulness, but a power argument cannot replace the measured decision-level explanation above.

## What the previous numbers establish

Primary means remain unchanged: Full versus Optuna is 46.846473 versus 48.568695 MAE on Diabetes, 0.075213 versus 0.089784 log loss on Cancer and 0.153372 versus 0.130307 on Wine. Every Full-versus-Optuna paired seed interval includes zero. Cold and Full coincide in all fifteen primary comparisons. No superiority claim is justified.

The exploratory rate-coverage variant later improved mean classification loss relative to Full but worsened Diabetes; all its relevant seed intervals also include zero. The 90 primary and 75 follow-up rows are completed measured experiments, not independent new populations. They do not measure diagnosis accuracy because those datasets were not assigned known failure-mode ground truth.

Both studies begin with a six-epoch MLP and compare fixed architecture/checkpoints under equal ceilings rather than identical realized CPU work. Early stopping, sample selection and continuous fixed fine-tuning versus restarted search trajectories change consumed epochs and steps. Donor cost is separately measured. Reusing these public datasets after examining their tests is exploratory, even with new seeds.

## Leakage, reproducibility and security findings

**Controls present.** Preprocessing fits only gradient-training rows; calibration has a separate fold; selection receives no test arrays; all methods for a task freeze before its test evaluation; test-label permutation tests check selection independence. Memory cases contain validation outcomes, while retrieval allowlists fields and strips test-only keys. Target dataset names/fingerprints are excluded. Configurations, data hashes, split indices, initial weights, selected checkpoints, software versions, actual costs and raw results are retained. Published studies remain immutable reference evidence.

**Limits and risks.** Validation is reused for diagnostics, epoch selection and trial selection, creating adaptive-overfitting risk. The split isolates exact duplicate feature vectors but cannot establish patient/site/time independence without those identifiers. Current packaged datasets have no exact feature duplicates; future duplicates would require cluster-aware proof. Dataset fingerprinting includes labels, so the additional name-based exclusion is important. Current retrieval does not require matching metric, output class count, hidden architecture or `model_type`; feature-count/row-count similarity cannot establish that Cancer and Wine have the same failure cause. Repeated stored cases can add repeated bonuses because rewards are summed over exact parameter matches rather than deduplicated independent evidence. A richer 3.0 memory must retain source/defect/model provenance and uncertainty and avoid treating correlated history as repeated independent support.

No diagnosed correlation can be described as a confirmed cause. Artificial corruption metadata must be kept outside the diagnostic/selection inputs and opened only for diagnosis scoring, except explicitly reviewed label-correction evidence made equally available to permitted controls. Natural real-data findings need uncertainty and alternative explanations because known causal ground truth is absent.

The server's numeric upload path rejects pickle/code and user-chosen file paths. Account IDs are enforced through owner-scoped reads, writes and downloads. Local unowned records remain quarantined until an administrator names a registered owner while holding the supervisor lock; first registration cannot claim them. New 3.0 reports, artifacts and memory require the same checks. Existing backups and data must not be copied into public distributable archives with private accounts or sessions.

## Test coverage and required next contracts

The 43 baseline Python cases cover old repair training, serialization, split/transform behavior, test-label independence, metrics and proof rejection, deadlines/cancel/recovery, authentication and explicit migration, owner-scoped completed downloads, comparative checkpoint equality, budgets, real Optuna, memory exclusion, exploratory rate coverage, benchmark API/exports/persistence, calibration boundary handling and optional adapter smoke/preflight. Six browser definitions cover the public presentation, account flows/isolation, old regression/classification workflows and the Research Benchmark's actual run, views, downloads and saved history.

What these tests do **not** establish: validated classification of underlying failures; blinded diagnosis accuracy against known corruptions; causal hypothesis verification; label-noise precision against reviewed labels; information insufficiency detection; leakage provenance detection; memory-plan sensitivity under matched contexts; cost/risk-aware intervention-family choice; independent transfer to unseen model/task sources; or superiority over a data-centric/specialized baseline.

The new implementation should preserve those existing paths while adding separate contracts for observable diagnostics versus sealed defect ground truth, controlled repair-versus-control arms, shared initialization and budgets, held-out evaluation, decision traces and alternative hypotheses, same-context/different-history plan changes, validation-only source-separated memory, and honest unsupported-model behavior. Benchmark 3.0 must report diagnosis quality separately from repair quality. A correct diagnosis with a failed repair and a successful repair with an unsupported diagnosis are distinct outcomes.

The audit gate is complete. TaskMint 3.0 source implementation may proceed without altering the historical evidence or claiming that its predecessor had a proven advantage.
