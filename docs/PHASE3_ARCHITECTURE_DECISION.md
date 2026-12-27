# Phase 3 — Next architecture decision

## Decision: broaden the existing CNN path incrementally

Choose a bounded extension of the existing concrete CNN adapter as the next phase. It reuses the tested safe checkpoint/export and independent-evaluation path while allowing one additional vision task or controlled CNN variant to be tested end to end. A fixed public dataset and frozen split can support objective task metrics, baseline comparisons, and failure cases without claiming generic PyTorch compatibility.

| Direction | Value and verification | Relative implementation cost/risk |
| --- | --- | --- |
| CNN extension | Builds on the existing Digits CNN path; image benchmarks and held-out evaluation are practical. | Lowest reuse cost; keep architecture and dataset allowlisted. |
| General Transformer | High potential breadth, but current implementation is only pinned SMS/BERT-tiny. General tokenizers, model families, and safe bundles multiply contracts. | High; difficult to make one objective acceptance slice representative. |
| RNN/LSTM | Useful for sequential signals, but current forecasting path is not a recurrent adapter. | Medium; time-series split leakage and temporal drift require careful evaluation. |
| GNN | Valuable for graph inputs, but no graph data/format or existing graph runtime contract is present. | High; data/schema and evaluation support would be new. |
| Autoencoder | Useful for representation and anomaly tasks, but reconstruction score alone is not a validated repair objective. | Medium/high; requires a task-specific downstream claim and independent labels. |

This is an engineering choice, not a measured user-demand ranking. No new architecture support is claimed until a named task passes upload/train/export/reload/independent-proof tests and bounded-resource checks.
