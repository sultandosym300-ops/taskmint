# Repair Memory evaluation

The benchmark memory schema records dataset name/fingerprint, task and model family, input/row counts, diagnostic pattern, initial validation loss, tested hypothesis, complete intervention settings, validation gain, success or failure, training epochs and CPU/wall cost. It contains no target test outcomes or test labels. The backend persists cases within their authenticated owner's workspace; the benchmark consumes a frozen snapshot.

Retrieval excludes the current dataset's name and fingerprint, irrespective of seed. Matching requires the same regression/classification task type. Similarity decreases with log distance in feature count and training row count and with a different diagnostic pattern. Recommendations retain both positive and negative outcomes, using bounded normalized validation gain weighted by similarity. Unrecognized/test-only keys are removed from retrieved cases. Only known finite candidate settings can affect actual trial choice.

## Cold versus assisted protocol

Cold TaskMint has no retrieval bonus. Full uses the same engine, trial cap, epoch cap and inclusive online CPU/wall limits, plus admissible donor recommendations. Optional warmup runs one cold donor search per requested dataset at the first seed, before evaluation. Donors never open test labels. Full's target recommendations come only from other requested datasets or earlier separately persisted donor cases.

One real regression task supplies no independent same-task donor. Therefore Diabetes should have zero matching transfer cases unless an independent external donor is explicitly supplied. Breast Cancer and Wine permit a preliminary transfer experiment between different classification tasks and model output widths. That is a small two-task experiment, not evidence of universal experience transfer. Multiple seeds of the same dataset do not count as independent donors.

The report records first useful trial, inclusive CPU/wall time to first validation gain, number of unsuccessful trials, final test quality, online search costs and separate donor construction costs. “Useful” means validation gain at discovery time, never hidden-test success. Compare paired cold/Full rows for each seed. Test gains may disagree with discovery gains; both remain visible. If Full has no matching cases its behavior should match cold except timing overhead.

Offline donor cost is not silently amortized away. For an end-to-end comparison, add donor construction to Full's online cost, or state an explicit reuse count and divide the relevant donor cost by that count. Reported online speed alone is insufficient to claim computational superiority. Donor cases from a historical database also have real sunk cost, even when not incurred again in a new run.

## What the present evidence can establish

The supplied run can determine whether this specific finite retrieval rule changes selections, failures, discovery time and final error on these datasets. It cannot establish a general causal benefit of memory, robust transfer across model families, or superiority on new domains. Poor results may reflect few donors, weak feature-based similarity, negative transfer or a heuristic prior favoring a narrow intervention family. Such explanations remain hypotheses unless tested on additional untouched datasets with a newly registered protocol. Do not retune the mechanism against the published hidden-test results and present that reuse as independent confirmation.
