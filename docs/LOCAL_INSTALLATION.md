# Local installation and release build

TaskMint runs on each owner's own computer. Training never uses the developer's computer as a shared service. The bundled static website and Studio talk to the same loopback engine. No paid API or cloud GPU is required.

## Windows

Install Python 3.11 with its Windows launcher once. Extract the complete project and open **Install TaskMint.cmd**. Choose **B** for tabular, signal and MuJoCo physics, or **F** for the full CPU stack including CNN, Transformers and the optional local language planner. Dependencies are installed into the project's isolated `.venv`; model/source downloads occur only for the requested supported scenarios. Internet is needed for the first install and uncached open data/models.

Then open **Start TaskMint.cmd**, and visit http://127.0.0.1:8740/studio/. Stop with Ctrl+C. The archive includes `frontend/out`, so Node.js is not needed to run this release. Building changed frontend sources requires Node.js 22+ and `npm ci; npm run build` in `frontend`.

The full CPU stack uses explicit PyTorch CPU wheels and needs several GB of free disk space. 16 GB RAM was available on the development computer; small CPU experiments were actually tested. CUDA was not tested. Do not select GPU mode based solely on the presence of an NVIDIA card.

## Reproducing a Windows installer

Create the portable archive using `python scripts/package-release.py --output ../TaskMint-10.0.zip`. It excludes private databases, accounts, runtime caches, virtual environments and build dependencies, while retaining source, frontend build, research evidence and standalone examples. Existing local data is untouched.

On Windows, build an IExpress self-extracting installer:

```powershell
& .\scripts\build-windows-installer.ps1 -Archive ..\TaskMint-10.0.zip -Output ..\TaskMint-10.0-Setup.exe
```

The installer extracts into a new timestamped folder under the owner's LocalAppData Programs directory, then opens the same base/full dependency installer. It never replaces a prior installation or deletes its data. This is a local development distribution, without a publisher code-signing certificate; it is not a managed enterprise installer. Python 3.11 remains a documented prerequisite.

## Linux/macOS

Use Python 3.11, `python -m venv .venv`, install `requirements.txt` (and optionally CPU torch plus `requirements-deep.txt`), then run `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8740`. These instructions are provided, but the current end-to-end release was tested on Windows only.

## Website and engine separation

`frontend/out` is a static Next.js export. The presentation can be hosted on Vercel or another static host separately from the local engine. Remote hosting does not provide remote training or expose a developer engine to users. This release does not deploy a public service or configure a public account backend. Local Studio requires the locally started authenticated loopback engine; do not put an unauthenticated proxy in front of it.

Sources: [PyTorch local installation](https://pytorch.org/get-started/locally/); the exact Next.js static-export and client-component guides shipped with the installed framework were read during implementation.
