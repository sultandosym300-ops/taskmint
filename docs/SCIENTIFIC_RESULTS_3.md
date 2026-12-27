# TaskMint 3.0 — measured scientific results

Both frozen studies completed: **864 controlled and 126 natural-data arm evaluations, 990 total**. The implementation executes diagnosis → hypothesis → bounded control/repair trials → frozen selection → independent proof → validation-only experience. It remains an exploratory rule-based research system. **These results do not establish general superiority over Optuna, ordinary fine-tuning or a specialist, and do not establish reliable autonomous causal diagnosis.**

## Protocol and provenance

The controlled study has 108 case/family/seed combinations and eight arms. It uses seeds 101, 211 and 307; ten recipes (seven requested failures plus calibration, declared unavailable features and clean controls); MLP and linear SGD; three attempts × twelve epochs; inclusive two-second CPU/wall caps. Fixed fine-tuning gets one continuous 36-epoch ceiling. A separately reported donor phase uses actual generated task experiments. No final test outcome or injected recipe label enters the ordinary selector. The specialist receives the known injected defect type as an explicit information advantage.

Ordinary controlled samples have 320 rows and 8 inputs; the overfit recipe has 180 rows and 20 inputs. Label corruption affects 10% of training labels. Class imbalance subsamples the training minority, so actual retained counts vary by seed. Exact indices, sample sizes, source hashes, initialization, architecture, capacity mappings, parameters and checkpoints are included in each manifest/row. Initial hidden width is normally 16, 2 for capacity-underfit and 64 for the overfit recipe; every arm shares the same original weights within that case. Linear models use the same feature input, with documented optional quadratic expansion.

The companion natural study uses measured Diabetes (442×10), Breast Cancer (569×30) and Wine (178×13, three classes), the same seeds and two families, seven arms and 126 evaluations. Natural causal defect labels are unknown. Dataset preprocessing fits gradient-training data only; calibration/validation/test remain separate. Natural resplits overlap and are not independent dataset replications.

## Diagnostic performance

At the predeclared evidence-score threshold 0.5, recall below means the injected recipe appeared among suspected hypotheses; top-1 means it received the highest score. A recipe may coexist with other finite-sample failures. Scores are not calibrated causal probabilities. Clean is not a fault class; its relevant result is false-alarm/abstention rate.

| Injected condition | Cases | Suspected recall | Top-1 |
| --- | ---: | ---: | ---: |
| class_imbalance | 6 | 1.000 | 1.000 |
| data_leakage | 12 | 1.000 | 1.000 |
| distribution_shift | 12 | 1.000 | 1.000 |
| label_noise | 12 | 0.500 | 0.000 |
| missing_features | 12 | 0.000 | 0.000 |
| optimization | 12 | 1.000 | 0.583 |
| overfitting | 12 | 0.417 | 0.417 |
| poor_calibration | 6 | 0.500 | 0.333 |
| underfitting | 12 | 1.000 | 0.750 |

**Clean controls raised at least one suspected fault in 11/12 cases (91.7%); only 1/12 abstained.** This is a serious specificity limitation relative to the no-injection label, even though short-trained clean models can still have ordinary underfit/estimation error. It prevents treating the present diagnostic policy as a trustworthy autonomous causal diagnostician. No threshold was retuned on these test outcomes. All high-confidence thresholds must be interpreted with the score caps: most heuristic classes cannot reach 0.9 by construction; zero high-confidence false alarms is not an independent reliability certificate.

The missing-information hypothesis deliberately remains non-identifiable, yielding zero detection recall rather than inventing a missing variable. Label-noise top-1 accuracy is zero. The review shortlist is more useful than that class decision: against known injected positions, mean shortlist precision/recall is 0.667/1.000 for regression and 0.444/0.667 for classification. These are preliminary controlled-data figures over related small cases; disagreement is not a verified incorrect label.

Leakage detection uses an explicitly declared unavailable-at-inference field; it is an audit success, not evidence of discovering arbitrary hidden leakage. Marginal KS shift detection recognizes the injected marginal shift but cannot establish concept/label-shift causality. Per-seed descriptive diagnostic intervals and all false alarms are retained in JSON.

## Held-out repair quality

Counts below compare Full with each reference across the 108 controlled cases. Lower/higher/equal are descriptive per-case outcomes, not a pooled loss across incompatible metrics or a significance test.

| Reference | Full lower loss | Full higher loss | Equal | Across-seed groups: favor Full / favor reference / unclear |
| --- | ---: | ---: | ---: | --- |
| original | 92 | 8 | 8 | 19 / 0 / 17 |
| finetune | 48 | 50 | 10 | 4 / 3 / 29 |
| optuna | 51 | 20 | 37 | 2 / 0 / 34 |
| data_centric | 51 | 28 | 29 | 7 / 1 / 28 |
| taskmint2 | 49 | 47 | 12 | 5 / 1 / 30 |
| repair3_cold | 11 | 17 | 80 | 0 / 1 / 35 |
| specialist | 16 | 28 | 64 | 1 / 3 / 32 |

Only 2/36 Full-versus-Optuna group intervals favor Full; the other 34 include zero. These are nominal exploratory paired Student-t intervals over three seeds across many contrasts, without confirmatory family-wise seed correction. Two favorable intervals out of many tests do not prove a general advantage. Full also loses against fine-tuning and the advantaged specialist on numerous cases. Losses versus Original are retained.

### Real-data mean test losses

Lower is better; Diabetes uses MAE, classification uses log loss. Each cell averages three overlapping resplits. No natural diagnostic accuracy is assigned.

| Dataset / family | Original | Fine-tune | Optuna | Data-centric | 2.0 | 3.0 cold | 3.0 Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| breast_cancer / linear | 0.137049 | 0.104268 | 0.109064 | 0.109160 | 0.106179 | 0.109160 | 0.109160 |
| breast_cancer / mlp | 0.182892 | 0.109901 | 0.108192 | 0.112581 | 0.121702 | 0.111531 | 0.111531 |
| diabetes / linear | 45.608749 | 45.580737 | 46.058990 | 45.663459 | 45.180157 | 45.280793 | 45.664310 |
| diabetes / mlp | 59.405605 | 49.077459 | 49.271505 | 49.017070 | 49.342694 | 49.098770 | 49.042970 |
| wine / linear | 0.541146 | 0.224035 | 0.260849 | 0.333353 | 0.183112 | 0.103851 | 0.103851 |
| wine / mlp | 0.967853 | 0.224162 | 0.476724 | 0.525607 | 0.374529 | 0.521005 | 0.521005 |

All six natural Full-versus-Optuna paired seed intervals include zero. Wine linear improves markedly in the observed means, while Wine MLP performs worse than Optuna and much worse than fixed fine-tuning. A repair policy that helps one family is not automatically beneficial in another. Full-versus-2.0 and Full-versus-cold natural comparisons also remain uncertain.

## What memory actually changed

In the controlled study, compatible real donor history changes the action sequence in **63/108** cases. Final test loss differs in **28/108**: Full is lower than cold in **11**, higher in **17**, and equal in **80**. Thus the mechanism influences decisions but its observed net utility is not positive evidence of a reliable advantage. Only one conditional group interval favors cold; all other cold/full group intervals include zero.

On natural data, memory changes **5/18** action sequences and **3/18** final losses: two lower, one higher, fifteen equal. Wine cannot retrieve the binary synthetic donor cases because class-count compatibility rejects them. Donor construction is separately charged; online Full timing must not be called an end-to-end speed improvement that ignores history cost.

The same-context/different-history unit test uses an explicitly constructed fixture only to prove ranking sensitivity. Published donor histories come from actual separately executed validation experiments. No fixture outcome or target test gain was inserted into benchmark memory.

## Compute and limits

| Study | Evaluations | Engine CPU s | Engine wall s | GPU s | Exhausted arm caps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Controlled | 864 | 97.312500 | 97.578000 | 0 | 0 |
| Natural | 126 | 18.765625 | 18.875000 | 0 | 0 |

Times are measured inside the study engine and include online diagnosis/search, shared initialization, donor generation and proof. Process import/startup and report serialization/rendering are outside those engine totals. Per-arm auxiliary OOF/domain fits, training runs, epochs, samples, parameters, mapped capacity and proof costs are retained separately. Equal caps are not identical FLOPs. Atomic library calls can overshoot on other machines. The existing 2.0 MLP path can emit a harmless batch-size clipping warning on small folds; it is not suppressed or relabeled as a failure.

## Evidence corrections without reselection

Each folder retains `report-recorded.json`, the original post-run JSON, plus the final `report.json`. A deterministic postprocessing correction replaces the meaningless clean-class accuracy with clean false-alarm/abstention measures, adds descriptive diagnostic seed intervals, and gives flattened memory traces a separate target-case identifier so donor IDs do not overwrite it. All training choices, predictions, per-arm rows and test losses are byte-equivalent under canonical serialization, with the invariant SHA recorded in `postprocessing`. The frozen execution code hashes remain intact. No benchmark was rerun or method tuned to improve these results.

## Reproducibility and remaining scientific work

Execution source is preserved in `examples/repair-scientist/execution-source`: all nine modules match the normalized pre-run hashes for both studies. Current source adds the optional scheduler (disabled for the published protocol) and the documented derived-summary corrections. The saved source capsule makes these post-run changes explicit. Configuration, data and random seeds are repeatable; measured CPU costs and borderline cost-aware rankings can vary by host, and the stored checkpoints remain the authoritative numerical artifacts.

Protocol clarification/deviation: the preregistration described the precommitted control too broadly. New repair/data-centric/Optuna/specialist arms use that control, while the preserved 2.0 MLP arm executes the old selector and retains its own proposal order. No control comparison is invented for legacy trials and no extra attempts are granted. These baseline differences are visible in `legacy_policy` and trial records. The fixed fine-tuning arm uses its declared continuous run. This clarification does not alter any measured row.

Use BENCHMARK_3_PROTOCOL.md and the saved config/frozen-code files. JSON and CSV retain every case, model architecture, sample size, injected issue, metric, cap, seed, baseline, candidate, uncertainty and limitation. Data-only checkpoints restore through the implemented adapters; no arbitrary Python/pickle is accepted.

The current failure-diagnosis heuristic overflags clean controls, often confuses label noise with underfit/optimization, and cannot identify missing information. The short-trained baselines leave optimization headroom. The finite action priors and related synthetic donors can recommend irrelevant repairs; the natural MLP Wine failure is an example. More independent reviewed tasks, explicit negative controls, diagnosis calibration on a separate development suite, stronger converged baselines and a new preregistered confirmation study are required. These are next research steps, not established improvements or a claim that the present system has learned universal repair.
