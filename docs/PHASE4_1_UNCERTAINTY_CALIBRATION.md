# Phase 4.1 uncertainty assessment

## Current score and evidence

Phase 4 uncertainty was the population standard deviation of completed exact-candidate validation gains, with zero when fewer than two exact observations existed. The exploration score was `1 / sqrt(count + 1)`, a hand-defined novelty bonus rather than measured information gain. In Phase 4 all 60 chosen decisions reported zero uncertainty and information value 1.0.

Phase 4.1 uses the exact candidate's observed standard deviation when available. For an unseen tuple it falls back to the observed validation-gain standard deviation across completed rows sharing the same learning rate. That is a transparent descriptive proxy. It is not a probability, confidence interval, posterior variance, or calibrated predictive distribution. The selector output now names its basis and says it is not calibrated.

## Rerun diagnostic

In 60 Phase 4.1 selected decisions, comparing the recorded predicted mean to the subsequent selected trial validation gain gave mean absolute error 0.964 and mean signed error +0.723. Only 4/60 (6.7%) fell inside predicted mean ± reported uncertainty. This selected-only check is not independent calibration: candidates were chosen adaptively, several predicted uncertainties are zero, and no repeated seed panel exists for each candidate. It is a warning against interpreting the score quantitatively, not a reliable coverage estimate.

The unit tests cover repeated-seed conflict classification, conservative hypothesis status, deterministic replay, related-parameter family evidence, test leakage rejection, invalid history rejection, and seeded tie diversity. They do not establish calibration. Production decisions must report `uncalibrated` until a predeclared repeated-candidate validation panel provides independent residuals and enough observations to estimate coverage. Do not use the held-out test set to fit or calibrate this score.

## Simple alternatives considered

The controlled comparison includes validation-only, validation plus observed uncertainty, validation plus cost, and validation plus exploration. Uncertainty-only produced the same observed result as validation-only and did not show quality improvement. This supports keeping the uncertainty output descriptive and declining to increase its weight based on this evidence. There is not enough repeated per-candidate data to claim one uncertainty estimator is calibrated or superior.
