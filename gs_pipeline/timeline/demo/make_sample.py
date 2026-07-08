"""Generate a tiny two-epoch sample site for the timeline compare demo.

    python -m gs_pipeline.timeline.demo.make_sample
    cd gs_pipeline/timeline/demo && python -m http.server 8777
    open http://localhost:8777/timeline_compare.html?site=sample_site/site.json

Writes sample_site/ (git-ignored) with two dated scene.ply files — an orange
cube (date A) and a blue sphere (date B) sharing one GPS world_offset — plus a
site.json manifest. Lets you exercise the split-screen compare without a real
training run.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from gs_pipeline.timeline.site_manifest import Epoch, write_site_manifest
from gs_pipeline.trainer.export_ply import write_inria_ply

SH_C0 = 0.2820947917738781
OFFSET = [500000.0, 4000000.0, 120.0]  # shared GPS frame for both dates


def _make_ply(path: Path, kind: str, color, seed: int, n: int = 4000) -> None:
    rng = np.random.default_rng(seed)
    if kind == "cube":
        pts = rng.uniform(-1, 1, size=(n, 3)).astype(np.float32)
    else:  # sphere shell
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts = v.astype(np.float32)
    col = np.tile(np.asarray(color, dtype=np.float32), (n, 1))
    sh_dc = ((col - 0.5) / SH_C0).astype(np.float32)          # linear RGB -> SH DC
    scales = np.full((n, 3), -3.0, np.float32)
    quats = np.zeros((n, 4), np.float32); quats[:, 0] = 1.0
    opac = np.full((n,), 5.0, np.float32)                     # ~opaque
    sh_rest = np.zeros((n, 0, 3), np.float32)
    write_inria_ply(out_path=path, means=pts, scales=scales, quats=quats,
                    opacities=opac, sh_dc=sh_dc, sh_rest=sh_rest)


def main() -> None:
    root = Path(__file__).resolve().parent / "sample_site"
    if root.exists():
        shutil.rmtree(root)
    (root / "2026-01-15").mkdir(parents=True)
    (root / "2026-03-01").mkdir(parents=True)
    _make_ply(root / "2026-01-15" / "scene.ply", "cube", [0.9, 0.4, 0.2], seed=0)
    _make_ply(root / "2026-03-01" / "scene.ply", "sphere", [0.3, 0.6, 0.95], seed=1)
    write_site_manifest(root / "site.json", "sample-lot", [
        Epoch("2026-01-15", "2026-01-15/scene.ply", OFFSET, 4000),
        Epoch("2026-03-01", "2026-03-01/scene.ply", OFFSET, 4000),
    ])
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
