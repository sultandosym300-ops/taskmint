# TaskMint

Local research platform for building and improving supported models. The interface and API run on your computer; SQLite user data stays in the local `data/` directory and is not part of this repository.

## Start on Windows

1. Install Python 3.11 and Node.js 22 or newer.
2. Run `Install TaskMint.cmd` once.
3. Run `Start TaskMint.cmd` and open <http://127.0.0.1:8740/>.

The installer creates the Python environment, installs pinned dependencies, and builds the Next.js frontend from source. Optional deep-learning features are listed in `requirements-deep.txt`.

## Engine scope

Supported paths include bounded numeric models, Digits CNN, SMS Transformer/LoRA, audio features, forecasting, and simulated planar-force navigation. Architecture support is explicit; arbitrary PyTorch, RNN/LSTM, GNN, and autoencoder repair are not claimed. Live physical training is a single in-process service worker and does not have hard process-level isolation.

## Phase 3 reports

- [Repair integrity](docs/PHASE3_REPAIR_INTEGRITY.md)
- [Research integrity](docs/PHASE3_RESEARCH_INTEGRITY.md)
- [Compute reliability](docs/PHASE3_COMPUTE_RELIABILITY.md)
- [Next architecture decision](docs/PHASE3_ARCHITECTURE_DECISION.md)
- [Engine overhaul audit](docs/ENGINE_OVERHAUL_AUDIT.md)

The latest synthetic numeric diagnosis replication found zero false confirmations in 96 clean controls and 330 detections among 336 injected faults. It does not establish causal diagnosis or reliability across model families.
