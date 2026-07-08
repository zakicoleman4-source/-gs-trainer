# Native Windows packaging (LichtFeld-style)

Goal: ship GS Studio as **"unzip and run" `.exe`** — the client needs only an
**NVIDIA driver (>= 570)**, no Docker, no CUDA toolkit, no compiler. This mirrors
how LichtFeld Studio distributes: **AOT-compile CUDA once in CI**, bake the
kernels into the shipped binary, and require only the runtime driver on the
client. The hard part (building gsplat's CUDA extension) is climbed **once in
CI**, not punted to the client (native bundle) or to a Docker Desktop dependency.

## The pinned matrix (mirror the proven Docker recipe)

| Component | Pin | Why |
|---|---|---|
| Python | 3.11 | matches the existing stack |
| torch | 2.4.1 + cu124 | same as the working Docker image |
| CUDA toolkit (CI build only) | 12.4 | matches torch's CUDA |
| gsplat | 1.4.0 | the version the Docker image already ships |
| GPU arches | `7.0;7.5;8.0;8.6;8.9;9.0` | Volta..Hopper, from CLAUDE.md |
| Client requirement | NVIDIA driver >= 570 | runtime only — no toolkit |

Pinning to the Docker image's exact stack maximizes confidence: it's a
known-good gsplat build, just retargeted from Linux to a Windows CI runner.

## Build pipeline (3 stages)

1. **gsplat wheel** — `.github/workflows/windows-wheel.yml` (this PR). A
   `windows-2022` runner installs the CUDA toolkit + torch-cu124, sets
   `TORCH_CUDA_ARCH_LIST`, and `pip wheel gsplat==1.4.0` so the CUDA extension is
   compiled **into** the wheel (no first-run JIT). Uploads `gsplat-*.whl`.
   *Status: written, not yet run — needs one Actions dispatch to shake out the
   Windows source build (nvcc/MSVC/arch flags are fiddly).*

2. **Freeze the app** — a PyInstaller job (added once stage 1 is green) installs
   the wheel + torch + `requirements-gpu.txt`, then `pyinstaller` bundles a
   **native entrypoint** into `GS Studio/` (onedir). Ships the CUDA runtime DLLs
   torch already vendors — nothing to install on the client.

3. **GPU smoke + sign** — import gsplat + run one rasterization + a short real
   train on a **GPU runner** (self-hosted or the client box; GitHub's hosted
   runners have no GPU), then code-sign the exe and zip it.

## Native entrypoint (differs from the Docker launcher)

`launcher/gsstudio.py` drives **Docker**. The native bundle instead runs the
stack **in-process**: start the `watcher` + the Streamlit UI locally and open the
browser — no container. That entrypoint (`gsstudio_native.py`) is written
alongside stage 2, reusing `watcher.run_forever` + the existing UI. The trainer,
UI, and pipeline code are unchanged; only the process host differs.

## What's verified vs not

- ✅ Recipe pinned to the proven Docker stack; workflow authored.
- ⚠️ **Not yet CI-run** — the Windows gsplat source build must be validated by a
  dispatch of `windows-wheel.yml`; expect 1-2 rounds of nvcc/arch-flag fixes.
- ⚠️ **GPU smoke pending** — needs a GPU runner or the client box (this dev box
  can't: it has CUDA 11.7, mismatched with torch cu124/cu128, and an MSVC newer
  than nvcc 11.7 supports — exactly why AOT-in-CI-with-a-pinned-matrix is the fix).

## The portal (separate, easy)

LichtFeld's `portal.lichtfeld.io` is just **account + payment + signed download
links** — training is local. Replicating it is a small web app (auth + Stripe +
release-artifact downloads), independent of the packaging above. Not the hard
part; do it after the wheel + freeze are green.
