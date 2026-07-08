"""Tests for the GS Studio launcher core (no Docker needed — dry-run + arg builder)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsstudio  # noqa: E402


def test_docker_run_args_shape():
    cfg = gsstudio.Config(image="img:1", container="c", port=8501, data_dir="/data")
    args = gsstudio.docker_run_args(cfg)
    assert args[:3] == ["docker", "run", "-d"]
    assert "--gpus" in args and args[args.index("--gpus") + 1] == "all"
    assert "-p" in args and "8501:8501" in args
    assert args[-1] == "img:1"                       # image is last
    # all four data volumes bind-mounted to /data/<name>
    joined = " ".join(args)
    for v in ("inbox", "outbox", "logs", "work"):
        assert f"/data/{v}" in joined


def test_docker_run_args_honors_port_and_gpu():
    cfg = gsstudio.Config(image="i", container="c", port=9000, data_dir="/d")
    cfg.gpus = "device=0"
    args = gsstudio.docker_run_args(cfg)
    assert "9000:8501" in args
    assert args[args.index("--gpus") + 1] == "device=0"


def test_url_property():
    assert gsstudio.Config(port=1234).url == "http://localhost:1234"


def test_start_dry_run_prints_command_and_does_nothing(capsys):
    cfg = gsstudio.Config(image="img:test", data_dir="/tmp/gs")
    rc = gsstudio.cmd_start(cfg, dry_run=True)
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("docker run -d")
    assert "img:test" in out


def test_stop_dry_run(capsys):
    rc = gsstudio.cmd_stop(gsstudio.Config(container="gsx"), dry_run=True)
    assert rc == 0
    assert "docker rm -f gsx" in capsys.readouterr().out


def test_status_dry_run(capsys):
    rc = gsstudio.cmd_status(gsstudio.Config(port=8501), dry_run=True)
    assert rc == 0
    assert "_stcore/health" in capsys.readouterr().out


def test_main_dispatch_start_dry_run(capsys):
    rc = gsstudio.main(["start", "--dry-run", "--image", "x:y", "--port", "7000"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "x:y" in out and "7000:8501" in out
