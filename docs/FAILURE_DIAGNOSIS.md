# Failure Detective 3.0

`repair3.diagnosis.investigate` accepts only observed train/calibration/validation inputs and a supported adapter. Injected defect truth and final test arrays are held outside this object. It returns nine competing hypotheses with observations, heuristic evidence scores, alternatives, suggested repairs and supporting/refuting experimental records. A score is not a calibrated probability and no hypothesis is automatically marked causally proven.

| Hypothesis | Evidence | Important limitation |
| --- | --- | --- |
| Label noise | Three-fold out-of-fold Ridge/logistic disagreement and robust residual tails | Hard valid examples, missing information and OOF model misspecification also disagree. Suggested rows require review. |
| Class imbalance | Training class counts and minority/majority ratio | Imbalance alone does not prove harm to the chosen metric. A weighted intervention is a separate test. |
| Overfitting | Measured train/validation gap and initial learning curve | Shift or validation noise can produce the same gap. |
| Underfitting | Training loss versus a constant predictor, followed by a capacity probe | Poor optimization and missing information remain alternatives. |
| Distribution shift | Marginal train/validation KS tests, corrected over input features | Marginal shift does not identify concept shift or distinguish all label/covariate mechanisms. |
| Missing information | Explicit non-identifiability, measurement recommendation | No unavailable measurement is invented or silently recovered. |
| Poor calibration | Validation probability calibration and reserved-fold temperature probe | Finite calibration folds and prior differences remain alternatives. |
| Optimization failure | Initial curve progress and training quality | Weak features or capacity can also explain slow progress. |
| Data leakage / provenance audit | Declared unavailable-at-inference fields or inconsistent preprocessing records | This is an explicit pipeline audit, not an autonomous discovery of every possible leakage mechanism. |

Natural Diabetes/Breast Cancer/Wine data have no annotated causal failure labels. Diagnoses there are observational hypotheses. Controlled recipes provide a known intervention label for evaluating detection, but the recipe is not guaranteed to be the only failure realized in a finite sample. Clean controls measure false alarms and abstention; ordinary model estimation error may still be present.

The current information hypothesis deliberately abstains from uniquely identifying missing features. Model disagreement never authorizes automatic label correction. `reviewed_targets` requires explicit review records, statuses and evidence references; those references are supplied provenance, not cryptographic proof of their truth. No such oracle corrections are supplied to the benchmark.
