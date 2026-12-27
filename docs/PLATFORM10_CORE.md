# TaskMint 10 local request-to-model Core

The executable Core is an explicit supported catalog. Natural language is mapped to validated operations; text and optional scientist advice never become shell commands or arbitrary Python. An opt-in local 135M instruction model can propose a catalog adapter for unmatched safe requests, subject to independent semantic/data guards. The local CPU supervisor executes owner-scoped durable jobs. Existing Studio and repair functionality remain separate and available.

## Supported creation paths

| Request | Real implementation | Data and limitations |
|---|---|---|
| Train a wine classifier | standardized logistic regression; three regularization settings and prior baseline | scikit-learn packaged UCI Wine, CC BY 4.0; 178 rows, 13 features |
| Tabular classification / regression | numeric CSV, standardized logistic regression / ridge | owner labeled CSV; rights confirmation; 1 MB, 5000 rows, 64 features; no automatic labels |
| Forecast electricity time series | eight past observations, ridge versus persistence | needs owner chronological CSV; does not substitute unrelated data |
| Forecast CO2 time series | same real forecasting path | NOAA GML 1990–2019 monthly Mauna Loa observations, public scientific use and citation policy; 352 windows |
| Classify audio | PCM WAV → real FFT/rms/crossing features → logistic regression | 30–300 labeled owner WAV files; 16-bit, 4–48 kHz, ≤10 sec; rights confirmation |
| Classify spoken digits audio | same DSP classifier | pinned FSDD commit `26eb9aaf76e81b692f806f9140c2d2777410d7a1`, CC BY-SA 4.0; 60 actual 0/1 recordings by Jackson; **one speaker only**, no engine-fault claim |
| Classify handwritten digits | concrete `domains.vision` CPU CNN | packaged real 8×8 digits, safe tensor weights; optional deep dependencies |
| Classify SMS spam | concrete `domains.transformer` local BERT-tiny adaptation | UCI SMS labels, pinned public pretrained model; initial free download; optional deep dependencies |
| Simulate a virtual warehouse / maze robot | `worlds10.training` real MuJoCo+PPO wrapper | virtual planar navigation only; no real robot validation |

Cats/dogs without a supported dataset/adapter, general medical decisions, arbitrary code requests and real-world drone/robot control abstain. World planning is explicitly simulated and does not certify physical deployment.

## Data and evaluation

Numeric data must be finite and bounded. Identical features are deduplicated before random splits; conflicting labels fail. Training preprocessing is fit on training rows only. Classification is stratified; forecasting uses chronological partitions with an eight-window embargo so raw observations do not overlap partitions. Source labels are never described as automatically verified.

Three candidates are fit only on training rows and selected by validation loss. A frozen candidate and baseline are then evaluated once on held-out rows. A paired interval and observed per-class loss guard control classifier promotion; they are conditional small-data estimates, not causal or universal claims. CO2 temporal intervals are explicitly descriptive and **do not authorize formal promotion**; the candidate remains available as an explicit download. `selected` returns the baseline when the proof gate does not accept a candidate.

Owner holdout hashes are reserved in SQLite. A fresh owner CSV is rejected when any supplied feature vector overlaps a previous reserved test example; changing the split seed cannot evade this check. Packaged reference examples permit repeated demo runs and are not fresh scientific evidence. FSDD uses upstream recording indices 0–4 as test, 22–29 as validation and 5–21 as training, for both digits. Three seeds on this fixed deterministic audio/series path are repeated executions, not independent datasets.

## Durability, stopping and export

Numeric candidates emit durable checkpoints with JSON parameters, validation scores, dataset fingerprint and deterministic plan key. Cancellation is observed at stage/fit boundaries; the supervisor also enforces hard process limits. Resume restores completed candidates without refitting them. Only interrupted jobs before final evaluation can resume. A checkpoint can have one continuation; further recovery resumes that continuation. CNN/BERT/world adapters have their own bounded training; Core does not currently resume their partially trained state.

Model bundles contain portable model JSON, independent `predict.py`, feature schema, requirements, model card, metrics, proof, experiment history, data lineage and example input. No pickle loading is needed. Run `python -m pip install -r requirements.txt`, then `python predict.py example-input.json` outside TaskMint. Audio bundles accept a local PCM WAV file too. Deep adapters produce safe tensor bundles and independent inference; worlds produce a numeric controller and standalone inference. No TaskMint service is needed for any exported controller/model.

## Source acquisition

`platform10.knowledge.KnowledgeEngine` implements bounded live metadata searches for Wikimedia Commons, Openverse, Hugging Face Datasets, OpenStax, Project Gutenberg through Gutendex, and arXiv. HTTPS hosts are allowlisted; redirects are rejected; responses are limited to 2 MB/10 seconds. Per-owner caches preserve source responses, hashes, provenance and license assertions. A fixed counter limits fresh attempts, including failures, to 12/minute. Cached search results expire after 24 hours.

Only explicit reusable license metadata is marked provisionally eligible. Unknown arXiv/HF licenses require review. Gutenberg public-domain claims require jurisdiction review. OpenStax licenses must be explicit for the particular book; no site-wide license is assumed. Available Commons binaries can be acquired through cached material IDs, reusable license metadata and the reviewed `upload.wikimedia.org` host. Downloads are content-hashed and deduplicated. Other arbitrary binary hosts are refused.

**Search metadata and downloaded unlabelled images are not automatically training datasets.** Relevance, source rights, labeling, diversity and quality still require task-specific review. No general multimodal scraper, video preparation, automatic contradiction discovery or autonomous textbook-to-model training is claimed. FSDD/NOAA are separately predefined reviewed training adapters, with pinned audio source and cached data hashes. Public data availability may change; errors are reported without invented results.

## HTTP contract

All routes are authenticated and CSRF-protected by the existing app middleware; owner IDs come only from the session.

- `POST /api/v1/platform10/plan`: `{request, seed:17, seconds:20, epochs:6, dataset?, csv_text?, target?, audio_records?, rights_confirmed:false}`. Returns `status: ready|needs_data|unsupported`, `adapter`, engine, inputs/outputs, architecture candidates, knowledge needs, budget and risks. `dataset` is `wine|csv|audio|spoken_digits`; CSV selection never silently uses packaged Wine.
- `POST /api/v1/platform10/jobs`: same public config; returns durable research job. Owner data requires `rights_confirmed:true`. Combined encoded WAV data is limited to 8 MB.
- `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `POST /jobs/{id}/resume` under the same prefix.
- `GET /jobs/{id}/export?version=selected|original|candidate`: independent ZIP. `candidate` is explicit and may be scientifically unconfirmed.
- `POST /knowledge/search`: `{source,query,limit:3}`; returns items, actual status, hashes and license review state. `POST /knowledge/acquire`: `{id:<cached material id>}`.

## Reproduce the measured evidence

From the project directory use the configured Python environment:

```powershell
..\..\work\.venv\Scripts\python.exe -m pytest tests/test_platform10_core.py tests/test_platform10_api.py tests/test_platform10_knowledge.py -q
..\..\work\.venv\Scripts\python.exe scripts/run-platform10-benchmark.py --online-source-check
```

The second command downloads small public data on first execution; subsequent runs use the local cache. It writes `examples/platform10/report.json`, `RESULTS.md` and six model bundles. Published end-to-end timings describe warm local data caches. Results show measured comparisons with dummy/persistence baselines; they do not compare with Optuna/AutoGluon/Ray and do not establish reductions in labor, compute or data needs. The latest local source check retrieved metadata from all six adapters. Gutenberg failed on the first attempt and succeeded on retry; these are dated observations, not availability guarantees.

Unfinished: a broadly reliable learned semantic planner beyond this optional small catalog helper, arbitrary dataset schemas, unlabeled-data training, generic CNN/Transformer architecture discovery, causal data-repair experiments inside this creation flow, generalized curriculum research, all-source fully automatic legal determination, ONNX conversion, and real-world deployment certification. Existing repair/scientist/world modules are bounded separate implementations, not evidence that these open problems are solved.

## Optional local language planner

`platform10.local_planner` uses the official `HuggingFaceTB/SmolLM2-135M-Instruct` model, Apache-2.0, immutable revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The 269,060,552-byte safe tensor file is checked against upstream LFS SHA256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`; tokenizer/config files are checked against pinned Git blob IDs. The official model card was read through Firecrawl and warns that this small model primarily supports English and is not an authoritative source.

The helper is **off by default**. No model weights are downloaded at server startup or during inference. `GET /api/v1/platform10/local-planner` reports preparation status; the explicit authenticated `POST /api/v1/platform10/local-planner/prepare` downloads only the fixed verified files (about 273 MB total). Add `use_local_planner:true` to a plan/job request to enable the fallback. Preparation also works through `python -m platform10.local_planner --prepare`. No API key, cloud inference or GPU is needed.

Known deterministic requests bypass the LLM. Unmatched safe text is processed in an isolated local process with a 30-second hard timeout, one CPU thread, offline Hub/Transformers flags, fixed safe tensor model architecture, `trust_remote_code=False`, `local_files_only=True`, at most 768 input/16 generated tokens and a 20-second generation deadline. A fixed ChatML serializer is used instead of executing a downloaded template. A constrained token trie permits only catalog IDs or `unsupported`; outputs never select system commands, arbitrary models or new sources. One inference process per service can run at a time. Semantic and supplied-data guards reject mismatched proposals; unsafe/unsupported domains abstain. The decoder margin threshold is a heuristic, **not** calibrated correctness confidence.

`scripts/run-local-planner-benchmark.py` writes a fixed twelve-prompt gold file before inference and compares the feature disabled/enabled. The measured first report matched 8/12 adapter labels with rules and 9/12 with the optional helper. Four requests actually invoked the model (about 8.1–8.4 seconds each including isolated process startup). The helper repeatedly proposed SMS for unrelated tasks; guards rejected those, and a low-margin case abstained. One extra junk-inbox paraphrase mapped successfully. This small convenience result is not evidence of general semantic competence or superiority. The helper remains optional. Raw outputs, guard acceptance, timings, source revision and limitations are preserved in `examples/local-planner/report.json` and `RESULTS.md`.
