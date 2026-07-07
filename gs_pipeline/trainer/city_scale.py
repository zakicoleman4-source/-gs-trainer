"""City-scale partition planning: VRAM-aware, density-adaptive tiling.

The existing ``scene_partition.partition_scene`` tiles a large capture into a
grid sized purely by *camera count*.  That breaks down at city scale: a dense
downtown tile can carry 10× the points of a sparse residential tile, so a
uniform grid either OOMs on the dense tiles or wastes VRAM on the sparse ones.

This module plans the grid from **both** camera count and **point density** so
every block fits a target GPU VRAM budget, and produces a human-readable plan
the preflight UI can show *before* committing hours of GPU time — "your city
tiles into 6×5 = 30 blocks, densest block ≈ 4.1M points ≈ 18 GB, all fit a 24 GB
card, est. 9.5 h".

Everything here is pure numpy / stdlib — no torch, no gsplat — and is unit
tested.  The GPU-side per-block training it feeds is unchanged and lives in
``large_scene.py``.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_log = logging.getLogger(__name__)

# Mirrors trainer/config.yaml `budget:` defaults so planning matches training.
_PER_SPLAT_BYTES = 1280
_FIXED_OVERHEAD_BYTES = 3_000_000_000
_VRAM_SAFETY = 0.92


# ---------------------------------------------------------------------------
# Geometry helpers (exact, testable)
# ---------------------------------------------------------------------------

def up_axis_of(positions: np.ndarray) -> int:
    """Axis (0/1/2) with least positional variance = the 'up' axis for aerial data."""
    return int(np.argmin(np.var(np.asarray(positions, dtype=np.float64), axis=0)))


def _horizontal_axes(up_ax: int) -> list[int]:
    return [ax for ax in range(3) if ax != up_ax]


def tile_counts(
    positions: np.ndarray,
    up_ax: int,
    rows: int,
    cols: int,
    *,
    bounds: Optional[tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Exact count of ``positions`` falling in each (row, col) tile.

    Tiles span the horizontal bounding box of ``positions`` (or ``bounds`` =
    ``(h0_min, h0_max, h1_min, h1_max)`` if given, so cameras and points share a
    grid).  Returns an ``(rows, cols)`` int array.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape[0] == 0:
        return np.zeros((rows, cols), dtype=np.int64)
    ha = _horizontal_axes(up_ax)
    h = positions[:, ha]  # (N, 2)
    if bounds is None:
        h0_min, h0_max = float(h[:, 0].min()), float(h[:, 0].max())
        h1_min, h1_max = float(h[:, 1].min()), float(h[:, 1].max())
    else:
        h0_min, h0_max, h1_min, h1_max = bounds
    ext0 = max(h0_max - h0_min, 1e-9)
    ext1 = max(h1_max - h1_min, 1e-9)
    # Column index along horiz axis 0, row index along horiz axis 1.
    ci = np.clip(((h[:, 0] - h0_min) / ext0 * cols).astype(int), 0, cols - 1)
    ri = np.clip(((h[:, 1] - h1_min) / ext1 * rows).astype(int), 0, rows - 1)
    out = np.zeros((rows, cols), dtype=np.int64)
    np.add.at(out, (ri, ci), 1)
    return out


def horizontal_bounds(positions: np.ndarray, up_ax: int) -> tuple[float, float, float, float]:
    positions = np.asarray(positions, dtype=np.float64)
    ha = _horizontal_axes(up_ax)
    h = positions[:, ha]
    return (float(h[:, 0].min()), float(h[:, 0].max()),
            float(h[:, 1].min()), float(h[:, 1].max()))


# ---------------------------------------------------------------------------
# VRAM budgeting
# ---------------------------------------------------------------------------

def points_per_block_budget(
    vram_gb: float,
    *,
    per_splat_bytes: int = _PER_SPLAT_BYTES,
    fixed_overhead_bytes: int = _FIXED_OVERHEAD_BYTES,
    safety: float = _VRAM_SAFETY,
    splat_to_point_ratio: float = 3.0,
) -> int:
    """Max init points a single block should carry to fit ``vram_gb``.

    A block's final splats scale roughly ``splat_to_point_ratio`` × its init
    points (densification grows the cloud), and each splat costs
    ``per_splat_bytes``.  Invert the VRAM budget through that chain.  Returns a
    positive point cap (floored at 1).
    """
    usable = vram_gb * 1e9 * float(safety) - float(fixed_overhead_bytes)
    if usable <= 0:
        return 1
    max_splats = usable / float(per_splat_bytes)
    max_points = max_splats / max(splat_to_point_ratio, 1e-6)
    return max(1, int(max_points))


def block_est_vram_gb(
    n_points: int,
    *,
    per_splat_bytes: int = _PER_SPLAT_BYTES,
    fixed_overhead_bytes: int = _FIXED_OVERHEAD_BYTES,
    splat_to_point_ratio: float = 3.0,
) -> float:
    """Estimated peak VRAM (GB) to train a block with ``n_points`` init points."""
    splats = max(n_points, 0) * splat_to_point_ratio
    return (splats * per_splat_bytes + fixed_overhead_bytes) / 1e9


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

@dataclass
class BlockStat:
    row: int
    col: int
    n_cameras: int
    n_points: int
    est_vram_gb: float
    fits: bool


@dataclass
class CityPartitionPlan:
    rows: int
    cols: int
    vram_budget_gb: float
    point_cap_per_block: int
    blocks: list[BlockStat] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def n_blocks(self) -> int:
        return self.rows * self.cols

    @property
    def all_fit(self) -> bool:
        return all(b.fits for b in self.blocks) if self.blocks else True

    @property
    def max_block_points(self) -> int:
        return max((b.n_points for b in self.blocks), default=0)

    @property
    def max_block_vram_gb(self) -> float:
        return max((b.est_vram_gb for b in self.blocks), default=0.0)

    def to_dict(self) -> dict:
        return {
            "rows": self.rows, "cols": self.cols, "n_blocks": self.n_blocks,
            "vram_budget_gb": round(self.vram_budget_gb, 1),
            "point_cap_per_block": self.point_cap_per_block,
            "all_fit": self.all_fit,
            "max_block_points": self.max_block_points,
            "max_block_vram_gb": round(self.max_block_vram_gb, 1),
            "blocks": [
                {"row": b.row, "col": b.col, "n_cameras": b.n_cameras,
                 "n_points": b.n_points, "est_vram_gb": round(b.est_vram_gb, 1),
                 "fits": b.fits}
                for b in self.blocks
            ],
            "notes": self.notes,
        }

    def summary_text(self) -> str:
        status = "all blocks fit" if self.all_fit else "SOME BLOCKS EXCEED BUDGET"
        lines = [
            f"City partition plan: {self.rows} × {self.cols} = {self.n_blocks} blocks "
            f"(target {self.vram_budget_gb:.0f} GB/GPU)",
            f"  densest block: {self.max_block_points:,} pts "
            f"≈ {self.max_block_vram_gb:.1f} GB — {status}",
        ]
        for n in self.notes:
            lines.append(f"  - {n}")
        return "\n".join(lines)


def recommend_grid_for_vram(
    cam_positions: np.ndarray,
    xyz: np.ndarray,
    *,
    vram_gb: float,
    target_cameras_per_block: int = 150,
    max_grid_dim: int = 32,
    per_splat_bytes: int = _PER_SPLAT_BYTES,
    fixed_overhead_bytes: int = _FIXED_OVERHEAD_BYTES,
    safety: float = _VRAM_SAFETY,
    splat_to_point_ratio: float = 3.0,
) -> tuple[int, int]:
    """Recommend (rows, cols) so the densest tile's points fit ``vram_gb``.

    Starts from a camera-count grid, then subdivides the axis that reduces the
    densest tile fastest until the busiest tile is under the point cap (or the
    grid hits ``max_grid_dim`` per side).  Cameras and points share the camera
    bounding box so tiles line up.
    """
    cam_positions = np.asarray(cam_positions, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    n_cam = cam_positions.shape[0]
    if n_cam == 0:
        return 1, 1

    up_ax = up_axis_of(cam_positions)
    bounds = horizontal_bounds(cam_positions, up_ax)
    cap = points_per_block_budget(
        vram_gb, per_splat_bytes=per_splat_bytes,
        fixed_overhead_bytes=fixed_overhead_bytes, safety=safety,
        splat_to_point_ratio=splat_to_point_ratio,
    )

    # Seed from camera count (same spirit as scene_partition._auto_grid_size).
    n_blocks = max(1, round(n_cam / max(target_cameras_per_block, 1)))
    cols = max(1, int(math.ceil(math.sqrt(n_blocks))))
    rows = max(1, int(math.ceil(n_blocks / cols)))

    def densest_points(r: int, c: int) -> int:
        if xyz.shape[0] == 0:
            return 0
        return int(tile_counts(xyz, up_ax, r, c, bounds=bounds).max())

    # Subdivide until the busiest tile fits the point cap or we hit the limit.
    guard = 0
    while densest_points(rows, cols) > cap and max(rows, cols) < max_grid_dim:
        guard += 1
        if guard > 4 * max_grid_dim:
            break
        # Grow the axis whose refinement helps most: split the longer side.
        h0_min, h0_max, h1_min, h1_max = bounds
        if (h0_max - h0_min) / cols >= (h1_max - h1_min) / rows:
            cols = min(cols + 1, max_grid_dim)
        else:
            rows = min(rows + 1, max_grid_dim)
    return rows, cols


def plan_city_partition(
    cam_positions: np.ndarray,
    xyz: np.ndarray,
    *,
    vram_gb: float,
    target_cameras_per_block: int = 150,
    max_grid_dim: int = 32,
    per_splat_bytes: int = _PER_SPLAT_BYTES,
    fixed_overhead_bytes: int = _FIXED_OVERHEAD_BYTES,
    safety: float = _VRAM_SAFETY,
    splat_to_point_ratio: float = 3.0,
) -> CityPartitionPlan:
    """Produce a VRAM-aware tiling plan with per-block camera/point/VRAM stats."""
    cam_positions = np.asarray(cam_positions, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    rows, cols = recommend_grid_for_vram(
        cam_positions, xyz, vram_gb=vram_gb,
        target_cameras_per_block=target_cameras_per_block, max_grid_dim=max_grid_dim,
        per_splat_bytes=per_splat_bytes, fixed_overhead_bytes=fixed_overhead_bytes,
        safety=safety, splat_to_point_ratio=splat_to_point_ratio,
    )
    cap = points_per_block_budget(
        vram_gb, per_splat_bytes=per_splat_bytes,
        fixed_overhead_bytes=fixed_overhead_bytes, safety=safety,
        splat_to_point_ratio=splat_to_point_ratio,
    )

    up_ax = up_axis_of(cam_positions) if cam_positions.shape[0] else 1
    bounds = horizontal_bounds(cam_positions, up_ax) if cam_positions.shape[0] else (0, 1, 0, 1)
    cam_grid = tile_counts(cam_positions, up_ax, rows, cols, bounds=bounds)
    pt_grid = tile_counts(xyz, up_ax, rows, cols, bounds=bounds) if xyz.shape[0] else np.zeros((rows, cols), dtype=np.int64)

    blocks: list[BlockStat] = []
    for r in range(rows):
        for c in range(cols):
            npts = int(pt_grid[r, c])
            vram = block_est_vram_gb(
                npts, per_splat_bytes=per_splat_bytes,
                fixed_overhead_bytes=fixed_overhead_bytes,
                splat_to_point_ratio=splat_to_point_ratio,
            )
            blocks.append(BlockStat(
                row=r, col=c, n_cameras=int(cam_grid[r, c]), n_points=npts,
                est_vram_gb=vram, fits=(npts <= cap),
            ))

    notes: list[str] = []
    empty = sum(1 for b in blocks if b.n_cameras == 0)
    if empty:
        notes.append(f"{empty} tile(s) have no cameras (irregular city footprint) — "
                     "they will be skipped at train time")
    over = [b for b in blocks if not b.fits]
    if over:
        notes.append(f"{len(over)} tile(s) still exceed the point cap at the "
                     f"{max_grid_dim}×{max_grid_dim} grid limit — they will be "
                     "downscaled/decimated at train time to fit")
    return CityPartitionPlan(
        rows=rows, cols=cols, vram_budget_gb=float(vram_gb),
        point_cap_per_block=cap, blocks=blocks, notes=notes,
    )
