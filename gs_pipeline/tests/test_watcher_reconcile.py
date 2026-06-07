"""Watcher crash-reconciliation + heartbeat (no torch/streamlit needed)."""
from __future__ import annotations

from pathlib import Path

from gs_pipeline.trainer.job_state import (
    State,
    new_job_state,
    safe_read_state,
    state_path_for,
    write_state,
)
from gs_pipeline.trainer.watcher import (
    WatcherPaths,
    _reconcile_dead_subprocess,
    _write_worker_heartbeat,
)


def _paths(tmp_path: Path) -> WatcherPaths:
    return WatcherPaths(
        inbox=tmp_path / "in", work=tmp_path / "work",
        outbox=tmp_path / "out", logs=tmp_path / "logs",
    )


def test_reconcile_marks_nonterminal_job_failed(tmp_path):
    """A subprocess killed mid-training (no terminal state.json) is forced FAILED
    so the UI doesn't spin forever."""
    paths = _paths(tmp_path)
    job_id = "deadbeef0001"
    js = new_job_state(job_id)
    js.start_preflight()  # non-terminal
    sp = state_path_for(paths.work, job_id)
    write_state(js, sp)

    _reconcile_dead_subprocess(paths, job_id, returncode=-9)

    out = safe_read_state(sp)
    assert out is not None
    assert out.state == State.FAILED
    assert "abnormally" in (out.error_msg or "")


def test_reconcile_leaves_terminal_state_untouched(tmp_path):
    """A job that already recorded DONE must not be clobbered just because the
    process returned nonzero on shutdown."""
    paths = _paths(tmp_path)
    job_id = "deadbeef0002"
    js = new_job_state(job_id)
    js.mark_failed("real failure recorded by the subprocess itself")
    sp = state_path_for(paths.work, job_id)
    write_state(js, sp)

    _reconcile_dead_subprocess(paths, job_id, returncode=1)

    out = safe_read_state(sp)
    assert out.state == State.FAILED
    # Original message preserved — reconcile did NOT overwrite it.
    assert out.error_msg == "real failure recorded by the subprocess itself"


def test_reconcile_no_state_file_is_noop(tmp_path):
    """No state.json yet → nothing to reconcile (don't crash)."""
    paths = _paths(tmp_path)
    _reconcile_dead_subprocess(paths, "neverstarted01", returncode=-9)  # must not raise


def test_heartbeat_written_and_readable(tmp_path):
    from gs_pipeline.ui.health import worker_alive
    logs = tmp_path / "logs"
    assert worker_alive(logs) is None  # no heartbeat yet
    _write_worker_heartbeat(logs)
    assert worker_alive(logs) is True
