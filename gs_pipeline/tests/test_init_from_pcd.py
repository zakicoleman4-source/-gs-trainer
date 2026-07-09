"""Tests for ``gs_pipeline.trainer.init_from_pcd``."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from gs_pipeline.tests.fixtures.make_synthetic import build_bundle
from gs_pipeline.trainer.init_from_pcd import (
    DEFAULT_TARGET_MAX_POINTS,
    InitCloud,
    load_and_downsample,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_ply(
    out_path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    binary: bool = True,
    color_dtype: str = "u1",
) -> Path:
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if rgb is not None:
        fields += [("red", color_dtype), ("green", color_dtype), ("blue", color_dtype)]
    data = np.empty(xyz.shape[0], dtype=fields)
    data["x"] = xyz[:, 0]
    data["y"] = xyz[:, 1]
    data["z"] = xyz[:, 2]
    if rgb is not None:
        data["red"] = rgb[:, 0]
        data["green"] = rgb[:, 1]
        data["blue"] = rgb[:, 2]
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=not binary).write(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_load_synthetic_dense(tmp_path: Path):
    bundle = build_bundle(tmp_path / "b", n_points=3000)
    cloud = load_and_downsample(bundle.root / "dense.ply")
    assert isinstance(cloud, InitCloud)
    assert cloud.xyz.dtype == np.float32
    assert cloud.rgb.dtype == np.float32
    assert cloud.xyz.shape[1] == 3
    assert cloud.rgb.shape == cloud.xyz.shape
    # Colors must be normalized to [0,1].
    assert cloud.rgb.min() >= 0.0
    assert cloud.rgb.max() <= 1.0
    # Cube half-extent 0.5 => AABB ~ [-0.5, 0.5]; diagonal ~ sqrt(3).
    assert cloud.scene_extent == pytest.approx(np.sqrt(3.0), rel=0.05)


def test_returned_count_respects_target_cap(tmp_path: Path):
    rng = np.random.default_rng(0)
    # 50k random points in a [-1,1]^3 cube.
    xyz = rng.uniform(-1.0, 1.0, size=(50_000, 3)).astype(np.float32)
    rgb = (rng.uniform(0.0, 255.0, size=(50_000, 3))).astype(np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=2000)
    assert cloud.n_loaded == 50_000
    assert cloud.xyz.shape[0] <= 2000


def test_no_color_falls_back_to_gray(tmp_path: Path):
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-1.0, 1.0, size=(500, 3)).astype(np.float32)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb=None)
    cloud = load_and_downsample(ply, target_max_points=10_000)
    assert cloud.rgb.shape == cloud.xyz.shape
    np.testing.assert_allclose(cloud.rgb, 0.5, atol=1e-6)


def test_float_colors_are_clipped_not_rescaled(tmp_path: Path):
    """Some pipelines write float colors already in [0,1]. They must not be /255."""
    rng = np.random.default_rng(2)
    xyz = rng.uniform(-1.0, 1.0, size=(200, 3)).astype(np.float32)
    rgb = rng.uniform(0.0, 1.0, size=(200, 3)).astype(np.float32)
    # Write with float color dtype.
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4"),
              ("red", "f4"), ("green", "f4"), ("blue", "f4")]
    data = np.empty(200, dtype=fields)
    data["x"] = xyz[:, 0]; data["y"] = xyz[:, 1]; data["z"] = xyz[:, 2]
    data["red"] = rgb[:, 0]; data["green"] = rgb[:, 1]; data["blue"] = rgb[:, 2]
    el = PlyElement.describe(data, "vertex")
    out = tmp_path / "p.ply"
    PlyData([el], text=False).write(str(out))
    cloud = load_and_downsample(out, target_max_points=10_000)
    assert cloud.rgb.max() <= 1.0
    # If the loader incorrectly divided by 255, max would be near 1/255 = 0.004.
    assert cloud.rgb.max() > 0.05


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_and_downsample(tmp_path / "nope.ply")


def test_empty_ply_raises(tmp_path: Path):
    ply = _write_ply(tmp_path / "p.ply", np.zeros((0, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        load_and_downsample(ply)


def test_degenerate_aabb_raises(tmp_path: Path):
    # All points at the origin => zero extent.
    xyz = np.zeros((50, 3), dtype=np.float32)
    rgb = np.zeros((50, 3), dtype=np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    with pytest.raises(ValueError, match="degenerate"):
        load_and_downsample(ply)


def test_downsample_preserves_average_color(tmp_path: Path):
    """Each voxel's color is the mean of its source points."""
    # Two clusters of 100 red points each in two voxels.
    xyz = np.concatenate([
        np.full((100, 3), -0.4, dtype=np.float32) + np.random.default_rng(0).normal(0, 1e-3, (100, 3)).astype(np.float32),
        np.full((100, 3), +0.4, dtype=np.float32) + np.random.default_rng(0).normal(0, 1e-3, (100, 3)).astype(np.float32),
    ], axis=0)
    rgb = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (200, 1))
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=10_000, fixed_voxel_size=0.2)
    # All input was pure red; all output voxels must be ~red.
    np.testing.assert_allclose(cloud.rgb[:, 0], 1.0, atol=1e-3)
    np.testing.assert_allclose(cloud.rgb[:, 1], 0.0, atol=1e-3)
    np.testing.assert_allclose(cloud.rgb[:, 2], 0.0, atol=1e-3)


def test_aabb_and_extent_match_input(tmp_path: Path):
    xyz = np.array([
        [-1.0, -2.0, -3.0],
        [4.0, 5.0, 6.0],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    rgb = np.full_like(xyz, 0.5, dtype=np.float32) * 255
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb.astype(np.uint8))
    cloud = load_and_downsample(ply, target_max_points=100, fixed_voxel_size=10.0)
    np.testing.assert_allclose(cloud.aabb_min, [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(cloud.aabb_max, [4.0, 5.0, 6.0])
    np.testing.assert_allclose(cloud.scene_extent, np.linalg.norm([5.0, 7.0, 9.0]), rtol=1e-6)


def test_default_voxel_size_scales_with_scene_extent(tmp_path: Path):
    bundle = build_bundle(tmp_path / "b", n_points=3000)
    cloud = load_and_downsample(bundle.root / "dense.ply")
    # voxel_size_factor default is 1024 -> robust_scene_extent / 1024
    # (== scene_extent here: the cube cloud has no outliers).
    assert cloud.voxel_size == pytest.approx(cloud.robust_scene_extent / 1024.0, rel=0.01)
    assert cloud.robust_scene_extent == pytest.approx(cloud.scene_extent, rel=0.02)


def test_large_cloud_handled_under_cap(tmp_path: Path):
    """200k input -> default 1M cap is comfortably satisfied; no error."""
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-5.0, 5.0, size=(200_000, 3)).astype(np.float32)
    rgb = rng.uniform(0, 255, size=(200_000, 3)).astype(np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply)
    assert cloud.n_loaded == 200_000
    assert cloud.xyz.shape[0] <= DEFAULT_TARGET_MAX_POINTS
    assert cloud.xyz.shape[0] > 0


# ---------------------------------------------------------------------------
# Adaptive voxel refinement (fills the budget instead of undershooting)
# ---------------------------------------------------------------------------

def test_downsample_fills_budget_not_just_caps(tmp_path: Path):
    """Adaptive refinement lands the count near the target, not far below."""
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-1.0, 1.0, size=(50_000, 3)).astype(np.float32)
    rgb = rng.uniform(0, 255, size=(50_000, 3)).astype(np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    target = 2000
    cloud = load_and_downsample(ply, target_max_points=target)
    assert cloud.xyz.shape[0] <= target
    # Old doubling behavior could return ~target/8; refinement must fill
    # at least half the budget for a smooth uniform cloud.
    assert cloud.xyz.shape[0] >= target // 2


def test_fixed_voxel_size_skips_refinement(tmp_path: Path):
    """Pinned voxel size stays pinned (test hook must remain deterministic)."""
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-1.0, 1.0, size=(5000, 3)).astype(np.float32)
    ply = _write_ply(tmp_path / "p.ply", xyz)
    cloud = load_and_downsample(ply, target_max_points=100_000, fixed_voxel_size=0.25)
    assert cloud.voxel_size == 0.25


# ---------------------------------------------------------------------------
# Robust extent + outlier trim
# ---------------------------------------------------------------------------

def _cube_with_outliers(rng, n_cube=20_000, n_out=5, out_dist=100.0):
    cube = rng.uniform(-0.5, 0.5, size=(n_cube, 3)).astype(np.float32)
    outliers = rng.uniform(out_dist - 1.0, out_dist, size=(n_out, 3)).astype(np.float32)
    xyz = np.concatenate([cube, outliers], axis=0)
    rgb = rng.uniform(0, 255, size=(xyz.shape[0], 3)).astype(np.uint8)
    return xyz, rgb


def test_robust_extent_resists_outliers(tmp_path: Path):
    rng = np.random.default_rng(3)
    xyz, rgb = _cube_with_outliers(rng)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=50_000)
    # Raw extent is inflated by the 5 far points (~170 units); kept as-is.
    assert cloud.scene_extent > 100.0
    # Robust extent sees only the cube (diag ~ sqrt(3)).
    assert cloud.robust_scene_extent == pytest.approx(np.sqrt(3.0), rel=0.10)
    assert cloud.effective_extent() == cloud.robust_scene_extent
    # A "far outliers" warning is surfaced for the UI.
    assert any("outlier" in w.lower() or "robust" in w.lower() for w in cloud.warnings)


def test_outlier_trim_removes_far_points(tmp_path: Path):
    rng = np.random.default_rng(4)
    xyz, rgb = _cube_with_outliers(rng)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=50_000)
    assert cloud.n_trimmed == 5
    # No output point anywhere near the outlier cluster.
    assert float(np.abs(cloud.xyz).max()) < 2.0
    # Raw AABB still reflects the pre-trim cloud (true extent stays reachable).
    assert float(cloud.aabb_max.max()) > 90.0


def test_outlier_trim_can_be_disabled(tmp_path: Path):
    rng = np.random.default_rng(5)
    xyz, rgb = _cube_with_outliers(rng)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=50_000, outlier_trim=False)
    assert cloud.n_trimmed == 0
    # Outliers survive the voxel downsample (each sits alone in its voxel).
    assert float(cloud.xyz.max()) > 90.0


def test_trim_is_noop_on_clean_cloud(tmp_path: Path):
    rng = np.random.default_rng(6)
    xyz = rng.uniform(-1.0, 1.0, size=(10_000, 3)).astype(np.float32)
    rgb = rng.uniform(0, 255, size=(10_000, 3)).astype(np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=50_000)
    assert cloud.n_trimmed == 0
    assert cloud.robust_scene_extent <= cloud.scene_extent + 1e-6


def test_robust_extent_falls_back_when_percentiles_collapse(tmp_path: Path):
    """>99.9% coincident points => percentile band collapses => raw fallback."""
    xyz = np.zeros((10_000, 3), dtype=np.float32)
    xyz[-3:] = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    rgb = np.full((10_000, 3), 128, dtype=np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=50_000)
    # Raw extent is non-degenerate; robust falls back to it instead of 0.
    assert cloud.robust_scene_extent == pytest.approx(cloud.scene_extent)
    assert cloud.effective_extent() == pytest.approx(cloud.scene_extent)
    # Fallback must not trim (bounds are the raw AABB): spread points survive.
    assert cloud.n_trimmed == 0


# ---------------------------------------------------------------------------
# Color diagnostics
# ---------------------------------------------------------------------------

def test_colorless_cloud_flagged_and_warned(tmp_path: Path, caplog):
    rng = np.random.default_rng(7)
    xyz = rng.uniform(-1.0, 1.0, size=(500, 3)).astype(np.float32)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb=None)
    with caplog.at_level("WARNING", logger="gs_pipeline.trainer.init_from_pcd"):
        cloud = load_and_downsample(ply, target_max_points=10_000)
    assert cloud.has_color is False
    assert any("Save point colors" in w for w in cloud.warnings)
    assert any("no color" in rec.message for rec in caplog.records)


def test_near_constant_color_warned(tmp_path: Path, caplog):
    rng = np.random.default_rng(8)
    xyz = rng.uniform(-1.0, 1.0, size=(500, 3)).astype(np.float32)
    rgb = np.full((500, 3), 200, dtype=np.uint8)  # constant color
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    with caplog.at_level("WARNING", logger="gs_pipeline.trainer.init_from_pcd"):
        cloud = load_and_downsample(ply, target_max_points=10_000)
    assert cloud.has_color is True
    assert any("near-constant" in w for w in cloud.warnings)


def test_varied_color_no_warning(tmp_path: Path):
    rng = np.random.default_rng(9)
    xyz = rng.uniform(-1.0, 1.0, size=(500, 3)).astype(np.float32)
    rgb = rng.uniform(0, 255, size=(500, 3)).astype(np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb)
    cloud = load_and_downsample(ply, target_max_points=10_000)
    assert cloud.has_color is True
    assert cloud.warnings == []


# ---------------------------------------------------------------------------
# Dirty-export robustness
# ---------------------------------------------------------------------------

def test_nan_vertices_dropped(tmp_path: Path):
    rng = np.random.default_rng(10)
    xyz = rng.uniform(-1.0, 1.0, size=(1000, 3)).astype(np.float32)
    xyz[0, 0] = np.nan
    xyz[1, 2] = np.inf
    rgb = rng.uniform(0, 255, size=(1000, 3)).astype(np.uint8)
    ply = _write_ply(tmp_path / "p.ply", xyz, rgb, color_dtype="u1")
    cloud = load_and_downsample(ply, target_max_points=10_000)
    assert cloud.n_loaded == 998
    assert np.isfinite(cloud.xyz).all()
    assert np.isfinite(cloud.scene_extent)


def test_all_nan_cloud_raises(tmp_path: Path):
    xyz = np.full((10, 3), np.nan, dtype=np.float32)
    ply = _write_ply(tmp_path / "p.ply", xyz)
    with pytest.raises(ValueError):
        load_and_downsample(ply)


def test_backcompat_initcloud_defaults():
    """Externally constructed InitCloud (large_scene.subset_cloud pattern)
    must still work without the new fields."""
    cloud = InitCloud(
        xyz=np.zeros((1, 3), dtype=np.float32),
        rgb=np.full((1, 3), 0.5, dtype=np.float32),
        scene_extent=2.0,
        n_loaded=1,
        voxel_size=0.1,
        aabb_min=np.zeros(3, dtype=np.float32),
        aabb_max=np.ones(3, dtype=np.float32),
    )
    # Robust extent unset -> effective_extent falls back to scene_extent.
    assert cloud.effective_extent() == 2.0
    assert cloud.n_trimmed == 0
    assert cloud.has_color is True
    assert cloud.warnings == []
