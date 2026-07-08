"""GS Studio launcher (prototype).

The only thing an end user runs. It hides the infrastructure: starts the
gs-trainer Docker container with GPU passthrough, waits until the web UI is
healthy, and opens the browser. `stop`/`status` manage the container.

    python gsstudio.py start            # run container + open browser
    python gsstudio.py start --dry-run  # print the docker command, do nothing
    python gsstudio.py status
    python gsstudio.py stop

Prototype notes
---------------
- Pure Python stdlib so it runs + is testable now. For shipping, freeze to a
  single `GS Studio.exe` with PyInstaller, or port this ~200-line flow to Go for
  a static exe + a real system-tray icon (getlantern/systray). The docker
  orchestration below is identical either way.
- A system tray (start/stop/open/quit + GPU light) is the production shell; this
  prototype is the CLI core it would wrap.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_IMAGE = os.environ.get("GS_IMAGE", "swdsfd/gs-trainer:latest")
DEFAULT_CONTAINER = os.environ.get("GS_CONTAINER", "gsstudio")
DEFAULT_PORT = int(os.environ.get("GS_PORT", "8501"))
# Where the user's bundles/outputs live on the host (bind-mounted into the container).
DEFAULT_DATA = os.environ.get("GS_DATA", str(Path.home() / "GS Studio"))


@dataclass
class Config:
    image: str = DEFAULT_IMAGE
    container: str = DEFAULT_CONTAINER
    port: int = DEFAULT_PORT
    data_dir: str = DEFAULT_DATA
    gpus: str = "all"
    volumes: list = field(default_factory=lambda: ["inbox", "outbox", "logs", "work"])

    @property
    def url(self) -> str:
        return f"http://localhost:{self.port}"


def docker_run_args(cfg: Config) -> list:
    """Build the `docker run` argv for the container. Pure + deterministic so it
    can be unit-tested and shown via --dry-run (the CI-safe path)."""
    data = Path(cfg.data_dir)
    args = [
        "docker", "run", "-d",
        "--name", cfg.container,
        "--gpus", cfg.gpus,
        "-p", f"{cfg.port}:8501",
        "--restart", "unless-stopped",
    ]
    for vol in cfg.volumes:
        args += ["-v", f"{data / vol}:/data/{vol}"]
    args.append(cfg.image)
    return args


# ---------------------------------------------------------------------------
# Docker / health helpers
# ---------------------------------------------------------------------------

def _run(args: list, *, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=capture, text=True)


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return _run(["docker", "version", "--format", "{{.Server.Version}}"]).returncode == 0


def container_running(cfg: Config) -> bool:
    r = _run(["docker", "ps", "--filter", f"name=^{cfg.container}$", "--format", "{{.Names}}"])
    return cfg.container in (r.stdout or "")


def gpu_ok(cfg: Config) -> bool:
    """True if the Docker runtime can see the GPU (the #1 client deploy failure)."""
    r = _run(["docker", "run", "--rm", "--gpus", cfg.gpus, cfg.image, "nvidia-smi", "-L"])
    return r.returncode == 0 and "GPU" in (r.stdout or "")


def wait_healthy(cfg: Config, *, timeout_s: float = 120.0) -> bool:
    """Poll the Streamlit health endpoint until it responds or times out."""
    deadline = time.time() + timeout_s
    health = f"{cfg.url}/_stcore/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_start(cfg: Config, *, dry_run: bool, open_browser: bool = True) -> int:
    args = docker_run_args(cfg)
    if dry_run:
        print(" ".join(args))
        return 0
    if not docker_available():
        print("Docker is not installed or not running.\n"
              "  -> Install Docker Desktop and enable WSL2 GPU support, then retry.",
              file=sys.stderr)
        return 2
    for vol in cfg.volumes:
        (Path(cfg.data_dir) / vol).mkdir(parents=True, exist_ok=True)
    if container_running(cfg):
        print(f"{cfg.container} already running — opening {cfg.url}")
    else:
        # Remove any stopped container of the same name first.
        _run(["docker", "rm", "-f", cfg.container])
        r = _run(args)
        if r.returncode != 0:
            print(f"Failed to start container:\n{r.stderr}", file=sys.stderr)
            return 3
        print(f"Started {cfg.container}. Waiting for the app to come up…")
        if not wait_healthy(cfg):
            print("App did not become healthy in time. Check `gsstudio status` / Docker logs.",
                  file=sys.stderr)
            return 4
    if open_browser:
        webbrowser.open(cfg.url)
    print(f"GS Studio is ready at {cfg.url}")
    return 0


def cmd_stop(cfg: Config, *, dry_run: bool) -> int:
    args = ["docker", "rm", "-f", cfg.container]
    if dry_run:
        print(" ".join(args))
        return 0
    r = _run(args)
    print(f"Stopped {cfg.container}." if r.returncode == 0 else f"Nothing to stop ({cfg.container}).")
    return 0


def cmd_status(cfg: Config, *, dry_run: bool) -> int:
    if dry_run:
        print(f"would check: docker ps + {cfg.url}/_stcore/health")
        return 0
    if not docker_available():
        print("Docker: NOT available")
        return 2
    running = container_running(cfg)
    print(f"Container '{cfg.container}': {'running' if running else 'stopped'}")
    if running:
        healthy = wait_healthy(cfg, timeout_s=4)
        print(f"Web UI: {'healthy at ' + cfg.url if healthy else 'not responding yet'}")
    return 0


def cmd_open(cfg: Config, *, dry_run: bool) -> int:
    if dry_run:
        print(f"would open {cfg.url}")
        return 0
    webbrowser.open(cfg.url)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gsstudio", description="GS Studio launcher (prototype)")
    p.add_argument("command", choices=["start", "stop", "status", "open"])
    p.add_argument("--dry-run", action="store_true", help="print what would run, do nothing")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--container", default=DEFAULT_CONTAINER)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--data-dir", default=DEFAULT_DATA)
    p.add_argument("--no-browser", action="store_true", help="don't open the browser on start")
    return p


def main(argv=None) -> int:
    ns = build_parser().parse_args(argv)
    cfg = Config(image=ns.image, container=ns.container, port=ns.port, data_dir=ns.data_dir)
    if ns.command == "start":
        return cmd_start(cfg, dry_run=ns.dry_run, open_browser=not ns.no_browser)
    if ns.command == "stop":
        return cmd_stop(cfg, dry_run=ns.dry_run)
    if ns.command == "status":
        return cmd_status(cfg, dry_run=ns.dry_run)
    if ns.command == "open":
        return cmd_open(cfg, dry_run=ns.dry_run)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
