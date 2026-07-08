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


def test_trainer_launch_prefix_source_vs_frozen(monkeypatch):
    """From source the trainer is spawned via `python -m gs_pipeline...`; in a
    frozen app (no python/-m) the exe re-invokes itself via `__train__`."""
    import sys as _sys
    from gs_pipeline.trainer.watcher import _trainer_launch_prefix

    monkeypatch.setattr(_sys, "frozen", False, raising=False)
    assert _trainer_launch_prefix("py") == ["py", "-m", "gs_pipeline.trainer.pipeline"]

    monkeypatch.setattr(_sys, "frozen", True, raising=False)
    pref = _trainer_launch_prefix("py")
    assert pref == [_sys.executable, "__train__"]


def test_wait_with_heartbeat_refreshes_during_long_job(tmp_path):
    """The heartbeat must tick throughout the blocking subprocess wait, not just
    once per run-loop iteration — otherwise the UI flags 'worker dead' for the
    whole job (bug #6)."""
    import subprocess
    from gs_pipeline.trainer.watcher import _wait_with_heartbeat

    class _FakeProc:
        def __init__(self, timeouts: int):
            self._left = timeouts
            self.calls = 0
            self.returncode = 0

        def wait(self, timeout=None):
            self.calls += 1
            if self._left > 0:
                self._left -= 1
                raise subprocess.TimeoutExpired(cmd="trainer", timeout=timeout)
            return 0

    logs = tmp_path / "logs"
    proc = _FakeProc(timeouts=3)
    rc = _wait_with_heartbeat(proc, logs, interval=0.001)
    assert rc == 0
    assert proc.calls == 4  # 3 timeouts (each ticked heartbeat) + final success
    assert (logs / "worker_heartbeat.txt").is_file()


def test_recover_quarantines_crashed_bundle_instead_of_reinbox(tmp_path):
    """A bundle that crashed mid-training must be dead-lettered to inbox/failed/,
    NOT renamed back to a claimable name — else the watcher re-claims and
    re-trains it forever (bug #7)."""
    from gs_pipeline.trainer.watcher import (
        _recover_stale_claims, _claim_next, CLAIM_PREFIX,
    )
    paths = _paths(tmp_path)
    paths.inbox.mkdir(parents=True, exist_ok=True)
    job_id = "deadbeef0007"
    claim = paths.inbox / f"{CLAIM_PREFIX}{job_id}__scene.zip"
    claim.write_bytes(b"PK\x03\x04poison")
    js = new_job_state(job_id)
    js.start_preflight()  # non-terminal — looks like a crash mid-run
    write_state(js, state_path_for(paths.work, job_id))

    n = _recover_stale_claims(paths)
    assert n == 1
    assert safe_read_state(state_path_for(paths.work, job_id)).state == State.FAILED
    # Quarantined, not re-inboxed.
    assert (paths.inbox / "failed" / "scene.zip").is_file()
    assert not (paths.inbox / "scene.zip").exists()
    # And the watcher will NOT auto-reclaim it.
    assert _claim_next(paths.inbox, settle_seconds=0.0) is None


def test_recover_unclaims_never_started_job_for_resubmission(tmp_path):
    """A claim that never wrote state.json (died before starting) is genuinely
    retryable — it goes back to the inbox, not the dead-letter."""
    from gs_pipeline.trainer.watcher import _recover_stale_claims, CLAIM_PREFIX
    paths = _paths(tmp_path)
    paths.inbox.mkdir(parents=True, exist_ok=True)
    claim = paths.inbox / f"{CLAIM_PREFIX}beadfeed0008__scene.zip"
    claim.write_bytes(b"PK\x03\x04fake")
    # No state.json written.
    n = _recover_stale_claims(paths)
    assert n == 1
    assert (paths.inbox / "scene.zip").is_file()  # back in inbox for retry
    assert not (paths.inbox / "failed").exists()
