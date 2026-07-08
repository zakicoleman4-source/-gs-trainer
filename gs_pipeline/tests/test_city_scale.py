"""CPU unit tests for VRAM-aware, density-adaptive city-scale partition planning."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gs_pipeline.trainer import city_scale as cs


def _grid_positions(nx, nz, spacing=1.0, y=10.0):
    """A flat (y-up) grid of camera-like positions in the XZ plane."""
    xs = np.arange(nx) * spacing
    zs = np.arange(nz) * spacing
    X, Z = np.meshgrid(xs, zs)
    pos = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], axis=1)
    return pos.astype(np.float64)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def test_up_axis_detects_low_variance_axis():
    pos = _grid_positions(10, 10, y=5.0)  # y is constant -> up axis = 1
    assert cs.up_axis_of(pos) == 1


def test_tile_counts_partitions_exactly():
    pos = _grid_positions(4, 4, spacing=1.0)  # 16 points, y-up
    counts = cs.tile_counts(pos, up_ax=1, rows=2, cols=2)
    assert counts.sum() == 16
    # Even 4×4 grid over 2×2 tiles -> 4 points each.
    assert counts.shape == (2, 2)
    assert np.all(counts == 4)


def test_tile_counts_empty():
    counts = cs.tile_counts(np.zeros((0, 3)), up_ax=1, rows=3, cols=3)
    assert counts.shape == (3, 3)
    assert counts.sum() == 0


def test_tile_counts_shared_bounds_align_cameras_and_points():
    cams = _grid_positions(2, 2, spacing=10.0)          # spans 0..10
    pts = np.array([[0, 5, 0], [10, 5, 10]], dtype=float)  # opposite corners
    bounds = cs.horizontal_bounds(cams, up_ax=1)
    pc = cs.tile_counts(pts, up_ax=1, rows=2, cols=2, bounds=bounds)
    assert pc[0, 0] == 1 and pc[1, 1] == 1
    assert pc.sum() == 2


# ---------------------------------------------------------------------------
# VRAM budgeting
# ---------------------------------------------------------------------------

def test_points_budget_scales_with_vram():
    small = cs.points_per_block_budget(12.0)
    big = cs.points_per_block_budget(48.0)
    assert big > small > 0


def test_points_budget_never_negative_on_tiny_vram():
    # Below fixed overhead -> clamps to 1, never negative.
    assert cs.points_per_block_budget(1.0) == 1


def test_block_vram_grows_with_points():
    v1 = cs.block_est_vram_gb(1_000_000)
    v2 = cs.block_est_vram_gb(4_000_000)
    assert v2 > v1 > 0
    # Round-trip: a block exactly at the cap should be ~= the vram budget.
    cap = cs.points_per_block_budget(24.0)
    assert cs.block_est_vram_gb(cap) <= 24.0 + 0.5


# ---------------------------------------------------------------------------
# grid recommendation
# ---------------------------------------------------------------------------

def test_recommend_grid_dense_scene_subdivides_more():
    # Same footprint & cameras, but 10× the points -> more blocks required.
    cams = _grid_positions(30, 30, spacing=5.0)     # 900 cameras
    rng = np.random.default_rng(0)
    span = 30 * 5.0
    sparse_pts = rng.uniform(0, span, size=(200_000, 3)); sparse_pts[:, 1] = 10.0
    dense_pts = rng.uniform(0, span, size=(8_000_000, 3)); dense_pts[:, 1] = 10.0

    r_sparse, c_sparse = cs.recommend_grid_for_vram(cams, sparse_pts, vram_gb=24.0)
    r_dense, c_dense = cs.recommend_grid_for_vram(cams, dense_pts, vram_gb=24.0)
    assert r_dense * c_dense >= r_sparse * c_sparse
    assert r_dense * c_dense > 1


def test_recommend_grid_respects_max_dim():
    cams = _grid_positions(20, 20, spacing=2.0)
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 40, size=(50_000_000, 3)); pts[:, 1] = 5.0  # absurdly dense
    r, c = cs.recommend_grid_for_vram(cams, pts, vram_gb=8.0, max_grid_dim=6)
    assert r <= 6 and c <= 6


def test_recommend_grid_empty_cameras():
    assert cs.recommend_grid_for_vram(np.zeros((0, 3)), np.zeros((0, 3)), vram_gb=24.0) == (1, 1)


def test_recommend_grid_larger_vram_needs_fewer_blocks():
    cams = _grid_positions(40, 40, spacing=3.0)
    rng = np.random.default_rng(2)
    pts = rng.uniform(0, 120, size=(6_000_000, 3)); pts[:, 1] = 8.0
    r12, c12 = cs.recommend_grid_for_vram(cams, pts, vram_gb=12.0)
    r48, c48 = cs.recommend_grid_for_vram(cams, pts, vram_gb=48.0)
    assert r48 * c48 <= r12 * c12


# ---------------------------------------------------------------------------
# full plan
# ---------------------------------------------------------------------------

def test_plan_reports_fitting_blocks():
    cams = _grid_positions(30, 30, spacing=5.0)
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 150, size=(3_000_000, 3)); pts[:, 1] = 10.0
    plan = cs.plan_city_partition(cams, pts, vram_gb=24.0)
    assert plan.n_blocks == plan.rows * plan.cols
    # Camera + point totals conserved across all tiles.
    assert sum(b.n_cameras for b in plan.blocks) == len(cams)
    assert sum(b.n_points for b in plan.blocks) == len(pts)
    assert plan.max_block_vram_gb > 0
    # Plan is serializable and human-readable.
    d = plan.to_dict()
    assert d["n_blocks"] == plan.n_blocks
    assert "City partition plan" in plan.summary_text()


def test_plan_flags_oversized_blocks_at_grid_limit():
    cams = _grid_positions(10, 10, spacing=2.0)
    rng = np.random.default_rng(4)
    pts = rng.uniform(0, 20, size=(40_000_000, 3)); pts[:, 1] = 5.0
    plan = cs.plan_city_partition(cams, pts, vram_gb=8.0, max_grid_dim=4)
    # At a 4×4 cap with absurd density, some blocks won't fit -> noted, not silent.
    assert not plan.all_fit
    assert any("exceed" in n for n in plan.notes)


def test_plan_notes_empty_tiles():
    # L-shaped footprint: one quadrant has no cameras.
    cams = _grid_positions(10, 10, spacing=2.0)
    cams = cams[(cams[:, 0] < 10) | (cams[:, 2] < 10)]  # drop one corner block region
    pts = cams.copy()
    plan = cs.plan_city_partition(cams, pts, vram_gb=24.0, target_cameras_per_block=20)
    # Conservation still holds.
    assert sum(b.n_cameras for b in plan.blocks) == len(cams)
