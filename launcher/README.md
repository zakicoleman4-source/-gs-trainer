# GS Studio launcher (prototype)

The single thing an end user runs. It hides Docker: starts the `gs-trainer`
container with GPU passthrough, waits for the web UI to become healthy, and opens
the browser. Reuses the existing Linux image (where CUDA/gsplat already works) —
no native CUDA build on the client.

## Use

```bash
python gsstudio.py start              # run the container + open the browser
python gsstudio.py start --dry-run    # print the exact `docker run`, do nothing (CI-safe)
python gsstudio.py status
python gsstudio.py stop
```

Options: `--image`, `--container`, `--port`, `--data-dir`, `--no-browser`
(or env `GS_IMAGE`, `GS_CONTAINER`, `GS_PORT`, `GS_DATA`).

`--data-dir` (default `~/GS Studio`) holds `inbox/ outbox/ logs/ work/`,
bind-mounted into the container so bundles and outputs live on the host.

## What it does on `start`

1. Verify Docker is installed + running (clear message + exit 2 if not).
2. Create the host data dirs.
3. `docker run -d --gpus all -p 8501:8501 -v …:/data/… <image>`.
4. Poll `http://localhost:8501/_stcore/health` until ready.
5. Open the browser to the app.

`gpu_ok()` (runs `nvidia-smi` inside the container) is available for the tray's
GPU-ok light and reuses the same check the UI's `health.py` surfaces.

## Prototype status → production

This is the **CLI core**, pure Python stdlib, runnable + unit-tested now
(`pytest test_gsstudio.py`; the `docker run` arg builder + every `--dry-run`
path are covered without Docker). To ship it as *the Windows app*:

- **Freeze to `GS Studio.exe`** with PyInstaller (`pyinstaller --onefile --noconsole gsstudio.py`), **or** port this ~200-line flow to **Go** for a static exe with no Python runtime.
- **System tray** (start/stop/open/quit + GPU light) is the production shell around this core — `getlantern/systray` in Go, or `pystray` in Python.
- **Installer** (Inno Setup): silent Docker Desktop install, enable WSL2 + GPU, Start-menu icon, first-run image pull. This is the bulk of the remaining "dummy-proof" work — see the design spec.

The docker orchestration is identical across all of those; only the shell changes.
