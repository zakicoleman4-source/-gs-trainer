"""Tests for the post-training Gaussian splat filter module.

All tests are CPU-only and use small synthetic numpy arrays — no torch, no GPU,
no disk I/O.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import gs_pipeline.trainer.filter_splats as fs
from gs_pipeline.trainer.filter_splats import (
    FilterReport,
    filter_opacity,
    filter_scale,
    filter_scene,
    filter_statistical_outlier,
)

# ---------------------------------------------------------------------------
# Helpers to build synthetic splat arrays
# ---------------------------------------------------------------------------

def _inverse_sigmoid(x: float) -> float:
    """Convert a probability to its logit (inverse sigmoid)."""
    x = max(1e-7, min(1 - 1e-7, x))
    return math.log(x / (1.0 - x))


def _make_splats(
    n: int,
    *,
    opacities: np.ndarray | None = None,
    scales: np.ndarray | None = None,
    means: np.ndarray | None = None,
    sh_degree: int = 0,
):
    """Return (means, scales, quats, opacities, sh_dc, sh_rest) for *n* splats.

    Caller can override opacities (logits), scales (log-scale), or means;
    everything else gets sensible defaults.
    """
    if means is None:
        means = np.random.default_rng(42).standard_normal((n, 3)).astype(np.float32)
    if opacities is None:
        opacities = np.full(n, _inverse_sigmoid(0.5), dtype=np.float32)
    if scales is None:
        scales = np.full((n, 3), np.log(0.01), dtype=np.float32)
    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0  # identity quaternion
    sh_dc = np.random.default_rng(7).standard_normal((n, 3)).astype(np.float32)
    k = (sh_degree + 1) ** 2 - 1
    sh_rest = np.zeros((n, k, 3), dtype=np.float32)
    return means, scales, quats, opacities, sh_dc, sh_rest


# ---------------------------------------------------------------------------
# test_opacity_filter_removes_transparent
# ---------------------------------------------------------------------------

def test_opacity_filter_removes_transparent():
    """Splats below the opacity threshold are removed; those above are kept."""
    n = 100
    # 50 with actual opacity 0.001 (should be removed at threshold 0.01)
    # 50 with actual opacity 0.9 (should be kept)
    logits = np.array(
        [_inverse_sigmoid(0.001)] * 50 + [_inverse_sigmoid(0.9)] * 50,
        dtype=np.float32,
    )
    means, scales, quats, _, sh_dc, sh_rest = _make_splats(n)
    out = filter_opacity(means, scales, quats, logits, sh_dc, sh_rest, min_opacity=0.01)
    assert out[0].shape[0] == 50, f"expected 50, got {out[0].shape[0]}"
    # The kept splats should all have high opacity logits.
    kept_opacities = 1.0 / (1.0 + np.exp(-out[3]))
    assert np.all(kept_opacities >= 0.01)


# ---------------------------------------------------------------------------
# test_sor_removes_outliers
# ---------------------------------------------------------------------------

def test_sor_removes_outliers():
    """A tight cluster with a few distant outliers — outliers should be removed."""
    rng = np.random.default_rng(123)
    # 200 splats in a tight cluster around the origin.
    cluster = rng.normal(loc=0.0, scale=0.1, size=(200, 3)).astype(np.float32)
    # 5 outliers far away.
    outliers = rng.normal(loc=50.0, scale=0.1, size=(5, 3)).astype(np.float32)
    all_means = np.concatenate([cluster, outliers], axis=0)
    n = all_means.shape[0]
    means, scales, quats, opacities, sh_dc, sh_rest = _make_splats(n, means=all_means)
    out = filter_statistical_outlier(
        means, scales, quats, opacities, sh_dc, sh_rest,
        k=20, std_ratio=2.0,
    )
    n_kept = out[0].shape[0]
    # All 5 outliers should be gone (maybe a few cluster edge splats too,
    # but the count must be strictly less than the input).
    assert n_kept <= 200, f"expected <=200 kept, got {n_kept}"
    # The outlier means (>40) should not appear in the result.
    assert np.all(np.linalg.norm(out[0], axis=1) < 40.0)


# ---------------------------------------------------------------------------
# test_scale_filter_removes_oversized
# ---------------------------------------------------------------------------

def test_scale_filter_removes_oversized():
    """Splats with extreme scales are removed; normal ones are kept."""
    n = 100
    # 90 normal splats: exp(log(0.01)) = 0.01
    normal_scales = np.full((90, 3), np.log(0.01), dtype=np.float32)
    # 10 giant splats: exp(log(100)) = 100  (way above 10 * median)
    giant_scales = np.full((10, 3), np.log(100.0), dtype=np.float32)
    all_scales = np.concatenate([normal_scales, giant_scales], axis=0)
    means, _, quats, opacities, sh_dc, sh_rest = _make_splats(n)
    out = filter_scale(means, all_scales, quats, opacities, sh_dc, sh_rest, max_scale_factor=10.0)
    n_kept = out[0].shape[0]
    assert n_kept == 90, f"expected 90, got {n_kept}"


# ---------------------------------------------------------------------------
# test_filter_scene_chains_all
# ---------------------------------------------------------------------------

def test_filter_scene_chains_all():
    """The full chain applies all three filters and returns correct counts."""
    rng = np.random.default_rng(99)
    # 100 transparent (will be removed by opacity filter).
    # 100 normal (good cluster).
    # 50 oversized (will be removed by scale filter).
    # 5 scattered outliers (each far from everything; will be removed by SOR).
    n = 255
    opacities = np.concatenate([
        np.full(100, _inverse_sigmoid(0.001), dtype=np.float32),  # transparent
        np.full(100, _inverse_sigmoid(0.5), dtype=np.float32),    # normal
        np.full(50, _inverse_sigmoid(0.5), dtype=np.float32),     # oversized (opacity OK)
        np.full(5, _inverse_sigmoid(0.5), dtype=np.float32),      # outliers (opacity OK)
    ])
    scales = np.concatenate([
        np.full((100, 3), np.log(0.01), dtype=np.float32),   # transparent (scale OK)
        np.full((100, 3), np.log(0.01), dtype=np.float32),   # normal
        np.full((50, 3), np.log(1000.0), dtype=np.float32),  # oversized
        np.full((5, 3), np.log(0.01), dtype=np.float32),     # outliers (scale OK)
    ])
    cluster_means = rng.normal(0.0, 0.1, size=(250, 3)).astype(np.float32)
    # 5 isolated outliers — each at a unique distant location, not a cluster.
    outlier_means = np.array([
        [500, 0, 0], [0, 500, 0], [0, 0, 500], [-500, 0, 0], [0, -500, 0],
    ], dtype=np.float32)
    all_means = np.concatenate([cluster_means, outlier_means], axis=0)

    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0
    sh_dc = rng.standard_normal((n, 3)).astype(np.float32)
    sh_rest = np.zeros((n, 0, 3), dtype=np.float32)

    m, sc, q, o, dc, rest, report = filter_scene(
        means=all_means,
        scales=scales,
        quats=quats,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        min_opacity=0.01,
        sor_k=20,
        sor_std_ratio=2.0,
        max_scale_factor=10.0,
    )

    assert report.n_input == 255
    # After opacity: 100 transparent removed -> 155 left.
    assert report.n_after_opacity == 155
    # After scale: 50 oversized removed -> 105 left.
    assert report.n_after_scale == 105
    # After SOR: 5 isolated outliers removed -> ~100 (may lose a few cluster-edge).
    assert report.n_after_sor <= 102
    assert report.n_after_sor >= 95
    assert report.n_output == report.n_after_sor
    assert m.shape[0] == report.n_output
    assert isinstance(report.summary, str)
    assert "Filter:" in report.summary


# ---------------------------------------------------------------------------
# test_filter_preserves_good_splats
# ---------------------------------------------------------------------------

def test_filter_preserves_good_splats():
    """When all splats are well-behaved, none are removed."""
    rng = np.random.default_rng(55)
    # Use a full uniform grid so every point has near-identical k-NN distances
    # (no boundary truncation artefacts).
    side = 8
    n = side ** 3  # 512
    grid = np.stack(np.meshgrid(
        np.linspace(0, 1, side),
        np.linspace(0, 1, side),
        np.linspace(0, 1, side),
    ), axis=-1).reshape(-1, 3).astype(np.float32)
    means = grid
    opacities = np.full(n, _inverse_sigmoid(0.8), dtype=np.float32)
    scales = np.full((n, 3), np.log(0.05), dtype=np.float32)
    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0
    sh_dc = rng.standard_normal((n, 3)).astype(np.float32)
    sh_rest = np.zeros((n, 0, 3), dtype=np.float32)

    m, sc, q, o, dc, rest, report = filter_scene(
        means=means,
        scales=scales,
        quats=quats,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        sor_std_ratio=5.0,  # lenient — grid corners have larger k-NN dists than interior
    )
    assert report.n_output == n, f"expected {n} kept, got {report.n_output}"


# ---------------------------------------------------------------------------
# test_filter_empty_input
# ---------------------------------------------------------------------------

def test_filter_empty_input():
    """Edge case: 0 splats should not crash."""
    means = np.zeros((0, 3), dtype=np.float32)
    scales = np.zeros((0, 3), dtype=np.float32)
    quats = np.zeros((0, 4), dtype=np.float32)
    opacities = np.zeros((0,), dtype=np.float32)
    sh_dc = np.zeros((0, 3), dtype=np.float32)
    sh_rest = np.zeros((0, 0, 3), dtype=np.float32)

    m, sc, q, o, dc, rest, report = filter_scene(
        means=means,
        scales=scales,
        quats=quats,
        opacities=opacities,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
    )
    assert report.n_input == 0
    assert report.n_output == 0
    assert m.shape[0] == 0
    # Stage stats still present and serializable on empty input.
    assert len(report.stages) == 3
    import json
    json.dumps(report.to_dict())


# ---------------------------------------------------------------------------
# Adaptive SOR: catches floaters that classic SOR misses (masking effect)
# ---------------------------------------------------------------------------

def _contaminated_cloud():
    """500-point dense cluster + 100 scattered floaters (heavy contamination).

    The floaters inflate the global mean/std so much that the classic
    ``mean + std_ratio * std`` cutoff misses most of them.
    """
    rng = np.random.default_rng(7)
    cluster = rng.normal(0.0, 0.1, size=(500, 3)).astype(np.float32)
    floaters = rng.uniform(-5.0, 5.0, size=(100, 3)).astype(np.float32)
    return np.concatenate([cluster, floaters], axis=0)


def test_sor_adaptive_catches_masked_floaters():
    """Adaptive SOR removes floaters the classic cutoff misses, without
    eating more than the cap's worth of real geometry."""
    all_means = _contaminated_cloud()
    n = all_means.shape[0]
    splats = _make_splats(n, means=all_means)

    legacy = filter_statistical_outlier(*splats, k=20, std_ratio=2.0, adaptive=False)
    adapt = filter_statistical_outlier(*splats, k=20, std_ratio=2.0, adaptive=True)

    def floaters_left(kept_means):
        return int((np.linalg.norm(kept_means, axis=1) > 0.6).sum())

    # Classic SOR is masked by the contamination — floaters survive.
    assert floaters_left(legacy[0]) > 0
    # Adaptive SOR removes them all.
    assert floaters_left(adapt[0]) == 0
    # ...while keeping the vast majority of the real cluster:
    # gross screen only hits true floaters; statistical removals are capped
    # at 10% of the cloud.
    n_real_kept = int((np.linalg.norm(adapt[0], axis=1) <= 0.6).sum())
    assert n_real_kept >= 500 - int(0.10 * n)


def test_sor_adaptive_safer_on_clean_cloud():
    """On a perfectly clean uniform grid at std_ratio=2, classic SOR eats
    corner splats; adaptive SOR removes nothing (relative floor guard)."""
    side = 8
    grid = np.stack(np.meshgrid(
        np.linspace(0, 1, side),
        np.linspace(0, 1, side),
        np.linspace(0, 1, side),
    ), axis=-1).reshape(-1, 3).astype(np.float32)
    n = grid.shape[0]
    splats = _make_splats(n, means=grid)

    legacy = filter_statistical_outlier(*splats, k=20, std_ratio=2.0, adaptive=False)
    adapt = filter_statistical_outlier(*splats, k=20, std_ratio=2.0, adaptive=True)

    # The legacy cutoff removes good grid-corner splats even on clean data.
    assert legacy[0].shape[0] < n
    # The adaptive cutoff keeps every splat of the clean cloud.
    assert adapt[0].shape[0] == n


def test_sor_legacy_mode_matches_old_formula():
    """adaptive=False reproduces the exact legacy cutoff."""
    from scipy.spatial import KDTree
    all_means = _contaminated_cloud()
    n = all_means.shape[0]
    splats = _make_splats(n, means=all_means)
    out = filter_statistical_outlier(*splats, k=20, std_ratio=2.0, adaptive=False)

    d, _ = KDTree(all_means).query(all_means, k=21)
    md = d[:, 1:].mean(axis=1)
    expected = md <= (md.mean() + 2.0 * md.std())
    assert out[0].shape[0] == int(expected.sum())
    np.testing.assert_allclose(out[0], all_means[expected])


# ---------------------------------------------------------------------------
# Adaptive SOR: removal cap
# ---------------------------------------------------------------------------

def test_sor_cap_limits_statistical_removal():
    """With a tiny cap, gross floaters are still removed but statistical
    removals are bounded, and the report flags the cap."""
    rng = np.random.default_rng(123)
    cluster = rng.normal(0.0, 0.1, size=(200, 3)).astype(np.float32)
    outliers = rng.normal(50.0, 0.1, size=(5, 3)).astype(np.float32)
    all_means = np.concatenate([cluster, outliers], axis=0)
    n = all_means.shape[0]
    splats = _make_splats(n, means=all_means)

    out = filter_statistical_outlier(
        *splats, k=20, std_ratio=2.0, adaptive=True, max_remove_frac=0.01,
    )
    n_kept = out[0].shape[0]
    # All 5 gross outliers removed (uncapped)...
    assert np.all(np.linalg.norm(out[0], axis=1) < 40.0)
    # ...but at most floor(205 * 0.01) = 2 statistical removals on top.
    assert n_kept >= n - 5 - 2

    # The chained report records the cap.
    *_, report = filter_scene(
        means=all_means, scales=splats[1], quats=splats[2],
        opacities=splats[3], sh_dc=splats[4], sh_rest=splats[5],
        sor_std_ratio=2.0, sor_max_remove_frac=0.01,
    )
    sor_stage = report.stages[2]
    assert sor_stage["name"] == "sor"
    assert sor_stage["capped"] is True
    assert any("capped" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# Adaptive SOR: k adapts to tiny clouds
# ---------------------------------------------------------------------------

def test_sor_adaptive_k_on_tiny_cloud():
    """On a tiny cloud, k is reduced so the neighborhood stays local and an
    isolated outlier is still detected."""
    rng = np.random.default_rng(3)
    cluster = rng.normal(0.0, 0.05, size=(29, 3)).astype(np.float32)
    outlier = np.array([[30.0, 0.0, 0.0]], dtype=np.float32)
    all_means = np.concatenate([cluster, outlier], axis=0)
    splats = _make_splats(30, means=all_means)

    mask, stats = fs._sor_mask(all_means, k=20, std_ratio=2.0,
                               adaptive=True, max_remove_frac=0.10)
    # k capped at n // 3 = 10 for locality (instead of min(20, 29) = 20).
    assert stats["k_eff"] == 10
    # The outlier (last point) is removed.
    assert not mask[-1]


# ---------------------------------------------------------------------------
# k-NN brute-force fallback (no scipy)
# ---------------------------------------------------------------------------

def test_knn_brute_force_matches_kdtree():
    """The blockwise brute-force fallback matches the scipy KDTree path."""
    rng = np.random.default_rng(11)
    means = rng.normal(0.0, 1.0, size=(300, 3)).astype(np.float32)
    fast = fs._knn_mean_dists(means, k_eff=15)
    brute = fs._knn_mean_dists_brute(means, k_eff=15, block=64)
    np.testing.assert_allclose(fast, brute, rtol=1e-5, atol=1e-6)


def test_sor_without_scipy_uses_brute_force(monkeypatch):
    """Without scipy the SOR stage still runs (brute force) for small clouds."""
    monkeypatch.setattr(fs, "_load_kdtree", lambda: None)
    rng = np.random.default_rng(123)
    cluster = rng.normal(0.0, 0.1, size=(200, 3)).astype(np.float32)
    outliers = rng.normal(50.0, 0.1, size=(5, 3)).astype(np.float32)
    all_means = np.concatenate([cluster, outliers], axis=0)
    splats = _make_splats(205, means=all_means)
    out = filter_statistical_outlier(*splats, k=20, std_ratio=2.0)
    assert np.all(np.linalg.norm(out[0], axis=1) < 40.0)


def test_sor_without_scipy_skips_huge_clouds(monkeypatch):
    """Without scipy and above the brute-force limit, SOR is skipped with a
    warning instead of crashing — nothing is removed."""
    monkeypatch.setattr(fs, "_load_kdtree", lambda: None)
    monkeypatch.setattr(fs, "_BRUTE_FORCE_MAX_N", 50)
    rng = np.random.default_rng(123)
    all_means = np.concatenate([
        rng.normal(0.0, 0.1, size=(100, 3)).astype(np.float32),
        np.array([[500.0, 0.0, 0.0]], dtype=np.float32),
    ])
    splats = _make_splats(101, means=all_means)
    m, *_ , report = filter_scene(
        means=all_means, scales=splats[1], quats=splats[2],
        opacities=splats[3], sh_dc=splats[4], sh_rest=splats[5],
    )
    assert m.shape[0] == 101  # nothing removed
    assert report.stages[2]["skipped"] is True
    assert any("SOR skipped" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# Scale filter: scene-extent guard
# ---------------------------------------------------------------------------

def test_scale_scene_extent_guard():
    """A splat larger than the scene extent is removed even when the
    median-based threshold is too lenient; normal splats are untouched."""
    n = 100
    scales = np.full((n, 3), np.log(1.0), dtype=np.float32)
    scales[0] = np.log(5.0)  # below median*10 = 10, above scene_extent = 2
    splats = _make_splats(n, scales=scales)

    # Without scene_extent the lenient median threshold keeps it (legacy).
    out = filter_scale(*splats, max_scale_factor=10.0)
    assert out[0].shape[0] == n

    # With scene_extent it is removed; the 99 normal splats survive.
    out = filter_scale(*splats, max_scale_factor=10.0, scene_extent=2.0)
    assert out[0].shape[0] == n - 1
    assert np.all(np.exp(out[1]) <= 2.0)


# ---------------------------------------------------------------------------
# Report: per-stage stats, warnings, serializability
# ---------------------------------------------------------------------------

def test_report_stage_stats_and_serialization():
    """filter_scene reports per-stage counts/percentages and json-serializes."""
    import json
    rng = np.random.default_rng(5)
    means = rng.normal(0.0, 0.1, size=(200, 3)).astype(np.float32)
    splats = _make_splats(200, means=means)
    *_, report = filter_scene(
        means=means, scales=splats[1], quats=splats[2],
        opacities=splats[3], sh_dc=splats[4], sh_rest=splats[5],
        scene_extent=1.0,
    )
    assert [s["name"] for s in report.stages] == ["opacity", "scale", "sor"]
    for s in report.stages:
        assert s["n_before"] - s["n_removed"] == s["n_after"]
        assert 0.0 <= s["pct_removed"] <= 100.0
    assert report.stages[2]["adaptive"] is True
    d = report.to_dict()
    json.dumps(d)  # must be JSON-native
    assert d["n_input"] == 200
    assert "summary" in d and "stages" in d and "warnings" in d


def test_opacity_over_prune_warning():
    """Removing most splats at the opacity stage yields a warning (the stage
    itself is never relaxed — invisible splats are always safe to drop)."""
    n = 100
    logits = np.array(
        [_inverse_sigmoid(0.0001)] * 90 + [_inverse_sigmoid(0.9)] * 10,
        dtype=np.float32,
    )
    rng = np.random.default_rng(9)
    means = rng.normal(0.0, 0.1, size=(n, 3)).astype(np.float32)
    splats = _make_splats(n, means=means, opacities=logits)
    *_, report = filter_scene(
        means=means, scales=splats[1], quats=splats[2],
        opacities=logits, sh_dc=splats[4], sh_rest=splats[5],
        min_opacity=0.01,
    )
    assert report.n_after_opacity == 10
    assert any("opacity" in w for w in report.warnings)
    assert any("over-pruned" in w or "%" in w for w in report.warnings)
