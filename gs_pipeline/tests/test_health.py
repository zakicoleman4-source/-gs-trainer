"""UI system-health helpers (no torch / no streamlit)."""
from __future__ import annotations

import time

from gs_pipeline.ui.health import GPUStatus, gpu_status, worker_alive, write_heartbeat


def test_gpu_status_without_torch_reports_not_ok():
    """In a CPU-only env (no torch) the probe degrades to ok=False with a
    human-readable detail — never raises."""
    gs = gpu_status()
    assert isinstance(gs, GPUStatus)
    # torch isn't installed in the CPU test env, so this must be False.
    assert gs.ok is False
    assert gs.detail  # non-empty explanation


def test_worker_alive_unknown_then_true(tmp_path):
    logs = tmp_path / "logs"
    assert worker_alive(logs) is None
    write_heartbeat(logs)
    assert worker_alive(logs) is True


def test_worker_alive_stale_is_false(tmp_path):
    logs = tmp_path / "logs"
    write_heartbeat(logs)
    hb = logs / "worker_heartbeat.txt"
    old = time.time() - 600  # 10 min ago
    import os
    os.utime(hb, (old, old))
    assert worker_alive(logs, max_age_s=90) is False
