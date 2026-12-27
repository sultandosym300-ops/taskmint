# Optional CUDA execution

The default installation and both published studies use the sklearn CPU engine. PyTorch is optional and is not installed or downloaded by TaskMint. This machine has an NVIDIA RTX 3060 Laptop GPU with 6 GB, but its existing global PyTorch 2.14.0 build is CPU-only and the TaskMint virtual environment has no Torch package.

To enable CUDA, install a compatible CUDA-enabled PyTorch build into the same virtual environment used by the launcher, using the [official installation selector](https://pytorch.org/get-started/locally/). Verify `torch.cuda.is_available()` in that environment, then choose CUDA in Research Benchmark or set `"device": "cuda"` in a saved configuration. An unavailable runtime produces an actionable validation error before queuing work. CPU continues to work without this dependency.

The adapter preserves a common copied initial checkpoint across every arm in a CUDA study. It uses a compact ReLU MLP, Adam, bounded batches, deterministic algorithms and validation-only selection. The CUDA binary head has two logits while sklearn uses one: do not mix CPU and CUDA rows as if their architectures and numerical paths were identical. Compare methods within a backend. GPU epoch counters include synchronized training wall time and transfers; they are not kernel utilization or a complete GPU inference counter. CPU and total elapsed time are reported separately.

Verification here: real Torch adapter training on CPU, parameter changes, copied checkpoint equality, optimizer reset and missing-CUDA error handling passed. No actual CUDA experiment or acceleration factor is claimed. No large model was downloaded.
