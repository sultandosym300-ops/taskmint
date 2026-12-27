# Research method

1. **Validate and partition.** Require a numeric schema and measured labels. Hash each canonical feature vector, allocating 60% of buckets to training, 20% to validation and 20% to test. Identical vectors enter the same partition. The declared seed affects training and bootstrap sampling. The split policy stays fixed.
2. **Diagnose on validation.** Evaluate the baseline using the selected loss. Compare each group against its complement using a one-sided Mann–Whitney test with Bonferroni correction. Groups and complements need 12 observations. Interpret results as exploratory associations. Rank candidate groups for data acquisition based on validation loss and training scarcity with equal collection cost.
3. **Fit and select.** Rank four interventions with rule priorities and bounded bonuses from matching validation outcomes. The compact ReLU networks are actually estimated on CPU using mini-batch Adam. Refit transformations use training rows. Fine-tuning copies the baseline and its transformations. Checkpoint the best measured validation epoch. Stop after eight epochs without improvement. Select one trial using validation loss.
4. **Prove on holdout.** Record holdout use before calculating outcomes. Use paired feature-cluster bootstrap with 700 draws and a percentile 95% interval for absolute loss reduction. Require a strictly positive lower bound and no group with at least 12 observations exceeding the chosen relative tolerance. Report smaller groups descriptively. Report sensitivity as mean prediction shift under 2.5% baseline-scale Gaussian input perturbations.
5. **Record evidence.** Store completed trials as soon as they finish, including validation gain, hypothesis, epoch count and resource use. Attach held-out evidence to the chosen trial. Use prior validation outcomes for future ranking. Exclude the current dataset fingerprint from ranking. Return verified weights only when the acceptance rule passes.

CSV losses and denominators reflect rows. Paired resampling keeps exact feature duplicates together. The bootstrap estimates sampling uncertainty for the declared data distribution. Generalization to different sources, shifts, time periods, or dependent entities requires separately designed data and validation.

The synthetic benchmark deliberately starts from a weak affine model. Both tasks generate 900 rows from a deterministic interaction function with noise and measured synthetic targets. The results characterize this benchmark. In Worlds, generated twin scenarios expose constraint-checking errors and test a hand-authored policy in two domains with shared abstract rules.

## References

- [scikit-learn guidance on data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [FastAPI request files and uploads](https://fastapi.tiangolo.com/tutorial/request-files/)
- [Three.js renderer reference](https://threejs.org/docs/pages/WebGLRenderer.html)

- [scikit-learn MLPRegressor fitted parameter contract](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html)
