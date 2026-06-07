"""System-health checks surfaced on the UI landing page.

The single most common reason a client's run "does nothing" is that the GPU
isn't visible inside the container — a forgotten ``--gpus all``, a missing
NVIDIA Container Toolkit on the host, or a host-driver / CUDA mismatch. The
trainer then fails the instant a job starts, with no hint on the page, and the
user is left staring at a spinner. These helpers detect that *before* the user
uploads anything so the UI can say exactly what's wrong and how to fix it.

All checks degrade gracefully: they never raise, and they import torch lazily
so this module loads fine in CPU-only / no-torch environments (e.g. unit tests).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


HEARTBEAT_FILENAME = "worker_heartbeat.txt"


@dataclass
class GPUStatus:
    ok: bool
    name: str
    detail: str


def gpu_status() -> GPUStatus:
    """Probe for a usable CUDA GPU. Never raises."""
    try:
        import torch  # type: ignore
    except Exception as exc:  # torch missing / broken image
        return GPUStatus(
            ok=False, name="",
            detail=f"PyTorch is not importable ({exc}). The training image looks "
                   f"misconfigured — rebuild from a clean tag.",
        )
    try:
        if not torch.cuda.is_available():
            return GPUStatus(
                ok=False, name="",
                detail="No CUDA GPU is visible inside the container.",
            )
        props = torch.cuda.get_device_properties(0)
        gb = props.total_memory / 1e9
        return GPUStatus(ok=True, name=props.name, detail=f"{props.name} · {gb:.0f} GB VRAM")
    except Exception as exc:
        return GPUStatus(ok=False, name="", detail=f"GPU probe failed: {exc}")


def worker_alive(logs_dir, *, max_age_s: float = 90.0) -> Optional[bool]:
    """Is the trainer watcher's heartbeat fresh?

    Returns True/False, or None when the answer is unknown (no heartbeat file
    yet — e.g. the worker just started and hasn't ticked). Callers should treat
    None as "don't warn".
    """
    hb = Path(logs_dir) / HEARTBEAT_FILENAME
    if not hb.is_file():
        return None
    try:
        age = time.time() - hb.stat().st_mtime
    except OSError:
        return None
    return age <= max_age_s


def write_heartbeat(logs_dir) -> None:
    """Record a fresh worker heartbeat. Best-effort; never raises."""
    try:
        Path(logs_dir).mkdir(parents=True, exist_ok=True)
        (Path(logs_dir) / HEARTBEAT_FILENAME).write_text(
            str(time.time()), encoding="utf-8"
        )
    except OSError:
        pass
