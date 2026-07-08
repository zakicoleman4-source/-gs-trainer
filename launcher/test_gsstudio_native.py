"""Tests for the native entrypoint (no streamlit/torch/gsplat launch needed)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsstudio_native as gn  # noqa: E402


def test_train_subcommand_forwards_to_pipeline_cli(monkeypatch):
    """`__train__ …` must call pipeline._cli_main with the remaining args verbatim
    — this is the frozen app's crash-isolated training subprocess."""
    seen = {}
    import gs_pipeline.trainer.pipeline as pipe

    def fake_cli(argv):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr(pipe, "_cli_main", fake_cli)
    rc = gn.main(["__train__", "--job-id", "j1", "--bundle-zip", "b.zip"])
    assert rc == 0
    assert seen["argv"] == ["--job-id", "j1", "--bundle-zip", "b.zip"]


def test_run_parses_port_and_data_dir():
    ns = gn.build_parser().parse_args(["run", "--port", "9000", "--data-dir", "D", "--no-browser"])
    assert ns.command == "run" and ns.port == 9000
    assert ns.data_dir == "D" and ns.no_browser is True


def test_setup_data_env_creates_dirs_and_exports(tmp_path, monkeypatch):
    for env in ("GS_INBOX", "GS_OUTBOX", "GS_LOGS", "GS_WORK"):
        monkeypatch.delenv(env, raising=False)
    d = gn.setup_data_env(str(tmp_path / "data"))
    for sub, env in gn._ENV_FOR.items():
        assert (d / sub).is_dir()
        assert os.environ[env] == str(d / sub)


def test_watcher_paths_wires_config_and_dirs(tmp_path):
    wp = gn.watcher_paths(str(tmp_path / "data"))
    assert wp.inbox.name == "inbox" and wp.work.name == "work"
    # config_yaml resolves to the real bundled config in a source checkout.
    assert wp.config_yaml is None or wp.config_yaml.name == "config.yaml"


def test_app_and_config_paths_under_bundle_base():
    base = gn._bundle_base()
    assert gn.app_script_path() == base / "gs_pipeline" / "ui" / "app.py"
    assert gn.config_yaml_path() == base / "gs_pipeline" / "trainer" / "config.yaml"
    assert gn.app_script_path().is_file()  # present in a source checkout
