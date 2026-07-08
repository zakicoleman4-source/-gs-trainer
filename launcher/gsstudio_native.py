"""GS Studio native entrypoint — runs the whole stack IN-PROCESS on Windows, no
Docker. This is what a PyInstaller-frozen `GS Studio.exe` runs (the LichtFeld-
style "unzip and run" bundle: client needs only an NVIDIA driver).

Subcommands
-----------
run (default)   Start the inbox watcher (background thread) + the Streamlit UI,
                open the browser. The user drops a Metashape `*_splat_bundle.zip`
                into the UI; large/city scenes route to block training
                automatically (pipeline._select_trainer). Timeline compare demo
                is served alongside.
__train__       Hidden: run ONE job's pipeline (the crash-isolated subprocess the
                watcher spawns). In a frozen app there is no `python -m ...`, so
                the watcher re-invokes this exe with `__train__` — see
                watcher._trainer_launch_prefix. Forwards remaining args to
                pipeline._cli_main unchanged.

Everything training/city/timeline is the existing code; this only changes the
process host (in-process instead of Docker).
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

# When run as a loose script (dev), put the repo root on sys.path so gs_pipeline
# imports. In a frozen app gs_pipeline is bundled, so this is a no-op.
if not getattr(sys, "frozen", False):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

DEFAULT_PORT = int(os.environ.get("GS_PORT", "8501"))
DEFAULT_DATA = os.environ.get("GS_DATA", str(Path.home() / "GS Studio"))

# Env var each data subdir is exposed as (app.py + watcher read these).
_ENV_FOR = {"inbox": "GS_INBOX", "outbox": "GS_OUTBOX", "logs": "GS_LOGS", "work": "GS_WORK"}


def _bundle_base() -> Path:
    """Root to resolve bundled assets from — PyInstaller's _MEIPASS when frozen,
    else the repo root (this file is <repo>/launcher/gsstudio_native.py)."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def app_script_path() -> Path:
    return _bundle_base() / "gs_pipeline" / "ui" / "app.py"


def config_yaml_path() -> Path:
    return _bundle_base() / "gs_pipeline" / "trainer" / "config.yaml"


def setup_data_env(data_dir: str) -> Path:
    """Create the host data dirs and export them so the UI + watcher agree."""
    d = Path(data_dir)
    for sub, env in _ENV_FOR.items():
        (d / sub).mkdir(parents=True, exist_ok=True)
        os.environ[env] = str(d / sub)
    return d


def watcher_paths(data_dir: str):
    from gs_pipeline.trainer.watcher import WatcherPaths
    d = Path(data_dir)
    cfg = config_yaml_path()
    return WatcherPaths(
        inbox=d / "inbox", work=d / "work", outbox=d / "outbox", logs=d / "logs",
        config_yaml=cfg if cfg.is_file() else None,
    )


def start_watcher_thread(data_dir: str, stop_event) -> threading.Thread:
    """Run the inbox watcher in a daemon thread so it lives alongside the UI."""
    from gs_pipeline.trainer.watcher import run_forever
    paths = watcher_paths(data_dir)
    t = threading.Thread(
        target=run_forever, args=(paths,), kwargs={"stop_event": stop_event},
        name="gs-watcher", daemon=True,
    )
    t.start()
    return t


def run_streamlit(port: int) -> None:
    """Launch the Streamlit UI in-process (blocking). Uses the bootstrap API so
    it works inside a frozen exe where the `streamlit` CLI isn't on PATH."""
    from streamlit.web import bootstrap
    from streamlit import config as st_config

    st_config.set_option("server.port", port)
    st_config.set_option("server.headless", True)
    st_config.set_option("browser.gatherUsageStats", False)
    app = str(app_script_path())
    # streamlit >= 1.x: run(main_script_path, is_hello, args, flag_options)
    bootstrap.run(app, False, [], {})


def cmd_run(*, data_dir: str, port: int, open_browser: bool) -> int:
    setup_data_env(data_dir)
    stop = threading.Event()
    start_watcher_thread(data_dir, stop)
    if open_browser:
        threading.Timer(3.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    try:
        run_streamlit(port)
    finally:
        stop.set()
    return 0


def cmd_train(argv) -> int:
    """Hidden subprocess target: forward to the pipeline CLI unchanged."""
    from gs_pipeline.trainer.pipeline import _cli_main
    return _cli_main(argv)


# Heavy runtime deps a frozen build must contain. Importing them (no GPU needed)
# is the CI freeze sanity check — if PyInstaller missed one, this fails loudly.
# NB: not gs_pipeline.ui.app — it runs main() on import (streamlit executes it as
# a script by path, not as an import).
_SELFTEST_MODULES = (
    "numpy", "torch", "gsplat", "streamlit", "plyfile",
    "gs_pipeline.trainer.pipeline", "gs_pipeline.trainer.train_mcmc",
)


def cmd_selftest() -> int:
    import importlib
    for m in _SELFTEST_MODULES:
        importlib.import_module(m)
    print("selftest OK:", ", ".join(_SELFTEST_MODULES))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="GS Studio")
    sub = p.add_subparsers(dest="command")
    r = sub.add_parser("run", help="start the app (watcher + UI + browser)")
    r.add_argument("--port", type=int, default=DEFAULT_PORT)
    r.add_argument("--data-dir", default=DEFAULT_DATA)
    r.add_argument("--no-browser", action="store_true")
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Hidden training subcommand: pass everything after it straight through.
    if argv and argv[0] == "__train__":
        return cmd_train(argv[1:])
    if argv and argv[0] == "__selftest__":
        return cmd_selftest()
    ns = build_parser().parse_args(argv)
    # Default to `run` when no subcommand is given (double-clicked exe).
    if ns.command in (None, "run"):
        return cmd_run(
            data_dir=getattr(ns, "data_dir", DEFAULT_DATA),
            port=getattr(ns, "port", DEFAULT_PORT),
            open_browser=not getattr(ns, "no_browser", False),
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
