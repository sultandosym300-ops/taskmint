# Architecture

TaskMint 3.0 adds repair3/ alongside the preserved research/2.0 engine. Observed selection inputs exclude final test labels and injected-defect truth. Safe numeric adapters implement MLP/SGD-linear prediction, evaluation, epoch training, configuration, cloning and restoration. The controlled engine freezes candidates before independent proof. `/api/v1/repair-studies` reuses the existing supervised queue and SQLite storage, with protocol-specific owner-scoped histories and memory snapshots. The new Studio subpage exposes investigation, Brain, memory, scientific comparison and proof. No user Python or pickle loader was added.

TaskMint is a local application with account-scoped workspaces. The production entry point serves a static Next.js export and the versioned FastAPI interface from one origin. SQLite stores users, hashed sessions, artifacts, runs, and structured memory. A supervisor serializes CPU jobs and executes each job in a fresh process. An OS file lock prevents concurrent supervisors from recovering or claiming work from the same database.

Migration version 2 preserves existing resource IDs and adds ownership. Pre-account records remain unowned and inaccessible through account APIs until an offline administrator explicitly assigns a registered owner. Registration cannot claim them. Argon2id protects passwords; HttpOnly opaque session cookies and session-bound CSRF tokens protect authenticated writes. Store.scoped(owner) constrains resource reads, writes, reports and holdout consumption. Workers derive the owner from their claimed run. Authentication and password rotation issue sessions within the credential transaction. See AUTHENTICATION.md for deployment settings and current limitations.

Research Benchmark lives in research/, with an independent split/preprocessing and evaluation contract supporting multiclass MLPs. backend/benchmarks.py persists owner-scoped jobs, frozen memory snapshots, event logs and validation-only cases. The existing supervisor dispatches either a legacy numerical job or a research subprocess, serializing local training. A parent deadline and between-epoch CPU/wall checks bound work. Final test evaluation follows irrevocable arm selection. Data-only checkpoints and JSON/CSV/PDF exports avoid pickle execution. Published reference reports are explicitly loaded into the requesting user's history and never presented as newly executed training.

Studio uses five primary top tabs with contextual secondary tabs. The public landing, guide, registration and login remain separate from protected Studio and account pages. Three.js renders the original modular Core only when visible; GSAP manages scroll sequences. Reduced motion uses local module posters.

| Slice | Acceptance |
| --- | --- |
| Registration | Numeric JSON weights and CSV are validated before writing a resource |
| Research | Repeatable disjoint splits, real validation measurements, bounded training, and an independently implemented proof |
| Studio | Import, configure, monitor, cancel, read proof, download a passing checkpoint |
| Worlds | Deterministic shop and dispatch rules, action traces, reset, and measured transfer |
| Site | Eight linked sections, interactive core, mobile and reduced-motion layouts |

`adapters/tabular.py` owns the safe serialization contract and data preparation. `experiments/pipeline.py` selects and trains candidates using detached train and validation partitions. `verifiers/proof.py` receives the selected candidate and detached test partition. `workers` owns subprocess dispatch, cancellation and deadlines. `backend` owns HTTP and persistence. `worlds` owns deterministic states and verification. `frontend` consumes the versioned interface.
Fitted sklearn MLPRegressor and binary MLPClassifier networks can be exported with adapters.sklearn_export.export_mlp. Supported hidden activation is ReLU and supported hidden width is at most 64. Training continues through the data-only adapter.
