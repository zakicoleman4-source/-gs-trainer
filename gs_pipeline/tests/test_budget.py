"""Tests for ``gs_pipeline.trainer.budget``.

Mocks the GPU directly via ``GPUInfo`` — no torch import. Covers boundary
cases that historically broke similar trainers: huge scenes, tiny scenes,
oversized images, malformed inputs, quality presets.
"""
from __future__ import annotations

import math

import pytest

from gs_pipeline.trainer.budget import (
    COVERAGE_SPLATS_PER_CAMERA,
    DEFAULT_FIXED_OVERHEAD_BYTES,
    DEFAULT_PER_SPLAT_BYTES,
    DEFAULT_TARGET_CAP_RATIO,
    DEFAULT_TARGET_FLOOR,
    DEFAULT_VRAM_SAFETY,
    GPUInfo,
    MIN_VIABLE_SPLATS,
    QUALITY_ITERATIONS,
    QUALITY_TARGET_MULT,
    RESOLUTION_FLOOR_SIDE,
    compute_budget,
    compute_hard_cap_splats,
    compute_image_downscale,
    compute_max_splats_for_image,
    compute_target_splats,
    effective_vram_safety,
    fits_in_vram,
    recommended_max_image_side,
    scale_iterations_for_scene,
)


GB = 1_000_000_000

GPU_24GB = GPUInfo(name="RTX A5000", total_vram_bytes=24 * GB)
GPU_48GB = GPUInfo(name="RTX A6000", total_vram_bytes=48 * GB)


# ---------------------------------------------------------------------------
# hard_cap_splats
# ---------------------------------------------------------------------------

def test_hard_cap_scales_with_vram():
    cap_24 = compute_hard_cap_splats(24 * GB)
    cap_48 = compute_hard_cap_splats(48 * GB)
    assert cap_48 > cap_24
    # 48 GB has ~2.4x the headroom after fixed overhead (overhead doesn't scale).
    ratio = cap_48 / cap_24
    assert 2.0 < ratio < 2.7


def test_hard_cap_at_24gb_in_expected_range():
    """Sanity: 24 GB card should land near ~14.7 M splats per the plan math."""
    cap = compute_hard_cap_splats(24 * GB)
    assert 12_000_000 < cap < 17_000_000


def test_hard_cap_at_48gb_in_expected_range():
    cap = compute_hard_cap_splats(48 * GB)
    assert 30_000_000 < cap < 36_000_000


def test_hard_cap_rejects_too_small_gpu():
    # 2 GB total < 3 GB fixed overhead -> impossible.
    with pytest.raises(ValueError, match="GPU too small"):
        compute_hard_cap_splats(2 * GB)


def test_hard_cap_overrides_constants():
    """Custom fixed_overhead reduces the cap proportionally."""
    cap_normal = compute_hard_cap_splats(24 * GB)
    cap_more_overhead = compute_hard_cap_splats(24 * GB, fixed_overhead_bytes=5 * GB)
    assert cap_more_overhead < cap_normal


# ---------------------------------------------------------------------------
# target_splats
# ---------------------------------------------------------------------------

def test_target_uses_geom_when_dense_dominates():
    hard_cap = compute_hard_cap_splats(48 * GB)
    target, exceeded = compute_target_splats(
        dense_pts=1_000_000, total_megapixels=100.0, n_cameras=50,
        hard_cap_splats=hard_cap,
    )
    # geom = 12e6, texture = 3e6, coverage = 2.5e6 -> geom wins.
    expected_natural = 12 * 1_000_000
    assert target == min(expected_natural, int(hard_cap * DEFAULT_TARGET_CAP_RATIO))
    assert exceeded is False


def test_target_uses_texture_when_high_mp_low_dense():
    hard_cap = compute_hard_cap_splats(48 * GB)
    # dense small, MP huge -> texture wins.
    target, _ = compute_target_splats(
        dense_pts=10_000, total_megapixels=10_000.0, n_cameras=10,
        hard_cap_splats=hard_cap,
    )
    expected_texture = int(300_000 * math.sqrt(10_000.0))
    assert target == min(max(expected_texture, DEFAULT_TARGET_FLOOR),
                          int(hard_cap * DEFAULT_TARGET_CAP_RATIO))


def test_target_uses_coverage_when_many_cameras():
    hard_cap = compute_hard_cap_splats(48 * GB)
    target, _ = compute_target_splats(
        dense_pts=10_000, total_megapixels=1.0, n_cameras=400,
        hard_cap_splats=hard_cap,
    )
    expected_coverage = 50_000 * 400  # 20M
    assert target == min(expected_coverage, int(hard_cap * DEFAULT_TARGET_CAP_RATIO))


def test_target_respects_floor_for_tiny_scenes():
    hard_cap = compute_hard_cap_splats(24 * GB)
    target, _ = compute_target_splats(
        dense_pts=100, total_megapixels=0.1, n_cameras=1,
        hard_cap_splats=hard_cap,
    )
    assert target == DEFAULT_TARGET_FLOOR


def test_target_clips_to_cap_ratio_for_huge_scenes():
    hard_cap = compute_hard_cap_splats(24 * GB)
    target, exceeded = compute_target_splats(
        dense_pts=50_000_000, total_megapixels=10_000.0, n_cameras=1000,
        hard_cap_splats=hard_cap,
    )
    assert target == int(hard_cap * DEFAULT_TARGET_CAP_RATIO)
    assert exceeded is True


def test_target_quality_multiplier_increases_target():
    hard_cap = compute_hard_cap_splats(48 * GB)  # big GPU so we don't clip
    auto, _ = compute_target_splats(
        dense_pts=500_000, total_megapixels=100.0, n_cameras=50,
        hard_cap_splats=hard_cap, quality_mult=1.0,
    )
    maximum, _ = compute_target_splats(
        dense_pts=500_000, total_megapixels=100.0, n_cameras=50,
        hard_cap_splats=hard_cap, quality_mult=1.25,
    )
    assert maximum > auto
    assert maximum == int(auto * 1.25) or maximum == DEFAULT_TARGET_FLOOR or auto == DEFAULT_TARGET_FLOOR


def test_target_rejects_negative_inputs():
    hard_cap = compute_hard_cap_splats(24 * GB)
    with pytest.raises(ValueError):
        compute_target_splats(dense_pts=-1, total_megapixels=1.0, n_cameras=1, hard_cap_splats=hard_cap)
    with pytest.raises(ValueError):
        compute_target_splats(dense_pts=1, total_megapixels=-1.0, n_cameras=1, hard_cap_splats=hard_cap)
    with pytest.raises(ValueError):
        compute_target_splats(dense_pts=1, total_megapixels=1.0, n_cameras=-1, hard_cap_splats=hard_cap)
    with pytest.raises(ValueError):
        compute_target_splats(dense_pts=1, total_megapixels=1.0, n_cameras=1, hard_cap_splats=0)


# ---------------------------------------------------------------------------
# image_downscale
# ---------------------------------------------------------------------------

def test_image_downscale_below_cap_is_identity():
    side, factor = compute_image_downscale(1600)
    assert (side, factor) == (1600, 1.0)


def test_image_downscale_above_cap_scales_to_max():
    side, factor = compute_image_downscale(8000, max_image_side=2000)
    assert side == 2000
    assert factor == pytest.approx(0.25, rel=1e-6)


def test_image_downscale_rejects_zero_side():
    with pytest.raises(ValueError):
        compute_image_downscale(0)


# ---------------------------------------------------------------------------
# estimate_vram_bytes / fits_in_vram — must reflect *training* peak, not
# inference. The old 250 B/px estimate let the budget pick combos that OOM'd.
# ---------------------------------------------------------------------------

def test_vram_estimate_accounts_for_training_per_pixel_cost():
    """A 7.7 MP image's rasterizer term must be GBs, not a rounding error."""
    from gs_pipeline.trainer.budget import (
        estimate_vram_bytes, DEFAULT_FIXED_OVERHEAD_BYTES, PER_PIXEL_BYTES,
    )
    # per_pixel must be a *training*-scale number, well above the old 250.
    assert PER_PIXEL_BYTES >= 500
    # Image-only contribution (zero splats) for 3200x2400 must exceed ~3 GB.
    est = estimate_vram_bytes(0, 3200, 2400)
    image_term = est - DEFAULT_FIXED_OVERHEAD_BYTES
    assert image_term > 3 * GB


def test_vram_estimate_includes_intersection_density_term():
    """More splats at the same resolution must raise the estimate beyond the
    plain per-splat term (tile-intersection lists scale with density)."""
    from gs_pipeline.trainer.budget import estimate_vram_bytes, DEFAULT_PER_SPLAT_BYTES
    low = estimate_vram_bytes(1_000_000, 2000, 2000)
    high = estimate_vram_bytes(10_000_000, 2000, 2000)
    delta = high - low
    plain_splat_delta = 9_000_000 * DEFAULT_PER_SPLAT_BYTES
    assert delta > plain_splat_delta  # intersection term adds on top


def test_high_splat_highres_combo_correctly_rejected_on_24gb():
    """13 M splats + 3200x2400 must NOT be reported as fitting 24 GB.

    This is the exact production scenario that OOM'd six shipped images: the
    splat memory alone (~16.6 GB) plus a full-res image cannot coexist in the
    22 GB safety budget. The estimator must catch it.
    """
    from gs_pipeline.trainer.budget import fits_in_vram
    assert not fits_in_vram(24 * GB, 13_000_000, 3200, 2400)
    # ...but a sensibly reduced image side for that splat count does fit.
    assert fits_in_vram(24 * GB, 13_000_000, 1600, 1200)


# ---------------------------------------------------------------------------
# compute_budget (end-to-end)
# ---------------------------------------------------------------------------

def _typical_scene():
    """80 photos at 4000x3000 (12 MP)."""
    return [(4000, 3000)] * 80


def test_typical_scene_on_24gb_returns_sane_numbers():
    b = compute_budget(
        gpu=GPU_24GB,
        image_sizes=_typical_scene(),
        dense_pts=1_500_000,
        quality_preset="Auto",
    )
    assert b.n_cameras == 80
    # 24 GB card's table value is 3200px, but this scene wants 0.87*hard_cap
    # (~13M) splats. Those splats alone consume ~16.6 GB, so the *training*
    # VRAM estimate (corrected to account for the forward+backward rasterizer
    # buffers + tile-intersection lists) no longer fits a 3200px image. The
    # budget correctly steps the image side DOWN so the run actually fits —
    # this is the fix for the repeated production OOMs. We assert the side is
    # reduced below the table value and that every camera shares one factor.
    assert b.image_max_side < 3200
    assert b.image_max_side >= 1600  # not collapsed to the floor
    expected_factor = b.image_max_side / 4000
    assert b.downscale_factor == pytest.approx(expected_factor, rel=0.02)
    assert len(b.downscale_per_camera) == 80
    assert all(abs(f - expected_factor) < 0.02 for f in b.downscale_per_camera)
    # 12 * 1.5M dense = 18M; clipped at 0.87 * hard_cap_24gb
    assert b.target_splats == int(b.hard_cap_splats * DEFAULT_TARGET_CAP_RATIO)
    assert any("exceeds VRAM budget" in n for n in b.notes)
    # Iterations are auto-scaled for scene size + density (80 cams, 1.5M pts).
    assert b.iterations == scale_iterations_for_scene(
        QUALITY_ITERATIONS["Auto"], 80, 1_500_000
    )
    # The chosen (splats, image) combo must actually fit the training estimate.
    from gs_pipeline.trainer.budget import fits_in_vram
    _tw = int(4000 * b.downscale_factor)
    _th = int(3000 * b.downscale_factor)
    assert fits_in_vram(GPU_24GB.total_vram_bytes, b.target_splats, _tw, _th)


def test_same_scene_on_48gb_uses_more_splats():
    b24 = compute_budget(
        gpu=GPU_24GB, image_sizes=_typical_scene(), dense_pts=1_500_000,
    )
    b48 = compute_budget(
        gpu=GPU_48GB, image_sizes=_typical_scene(), dense_pts=1_500_000,
    )
    assert b48.target_splats > b24.target_splats


def test_simple_scene_under_full_budget_no_exceed_note():
    b = compute_budget(
        gpu=GPU_48GB,
        image_sizes=[(1024, 1024)] * 30,
        dense_pts=200_000,
        quality_preset="Auto",
    )
    assert b.downscale_factor == 1.0
    assert all(f == 1.0 for f in b.downscale_per_camera)
    assert b.target_splats < b.hard_cap_splats * DEFAULT_TARGET_CAP_RATIO
    assert not any("exceeds VRAM budget" in n for n in b.notes)


def test_scale_iterations_reference_scene_is_near_base():
    """At the reference scale (150 cams, normal density) the factor is ~1.0."""
    out = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 10_000)
    assert out == 40_000  # sqrt(150/150)=1.0, density mid → 1.0


def test_scale_iterations_more_cameras_more_iters():
    few = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 10_000)
    many = scale_iterations_for_scene(40_000, n_cameras=600, dense_pts=600 * 10_000)
    assert many > few


def test_scale_iterations_sparse_capture_boosted():
    """Sparse overlap (< 5k pts/cam) adds ~30% relative to normal density."""
    normal = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 10_000)
    sparse = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 1_000)
    assert sparse > normal


def test_scale_iterations_dense_capture_reduced():
    normal = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 10_000)
    dense = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 50_000)
    assert dense < normal


def test_scale_iterations_clamped_both_ends():
    # Tiny scene clamps at 0.5× base, huge scene clamps at 2.0× base.
    tiny = scale_iterations_for_scene(40_000, n_cameras=2, dense_pts=2 * 10_000)
    huge = scale_iterations_for_scene(40_000, n_cameras=100_000, dense_pts=100_000 * 10_000)
    assert tiny == 20_000   # 0.5 * 40k
    assert huge == 80_000   # 2.0 * 40k


def test_scale_iterations_rounds_to_thousand():
    out = scale_iterations_for_scene(40_000, n_cameras=83, dense_pts=83 * 10_000)
    assert out % 1000 == 0


def test_quality_preset_maximum_more_iterations_and_splats():
    auto = compute_budget(
        gpu=GPU_48GB, image_sizes=[(1024, 1024)] * 30, dense_pts=500_000,
        quality_preset="Auto",
    )
    maximum = compute_budget(
        gpu=GPU_48GB, image_sizes=[(1024, 1024)] * 30, dense_pts=500_000,
        quality_preset="Maximum",
    )
    # Same scene → same scale factor, so Maximum's larger base stays larger.
    assert maximum.iterations > auto.iterations
    assert maximum.iterations == scale_iterations_for_scene(
        QUALITY_ITERATIONS["Maximum"], 30, 500_000
    )
    assert auto.iterations == scale_iterations_for_scene(
        QUALITY_ITERATIONS["Auto"], 30, 500_000
    )
    assert maximum.target_splats >= auto.target_splats


def test_unknown_quality_preset_raises():
    with pytest.raises(ValueError, match="unknown quality preset"):
        compute_budget(
            gpu=GPU_24GB, image_sizes=[(1024, 1024)], dense_pts=1000,
            quality_preset="Ultra",
        )


def test_empty_image_list_raises():
    with pytest.raises(ValueError, match="image_sizes is empty"):
        compute_budget(gpu=GPU_24GB, image_sizes=[], dense_pts=1000)


def test_zero_dense_pts_raises():
    with pytest.raises(ValueError, match="dense_pts must be positive"):
        compute_budget(gpu=GPU_24GB, image_sizes=[(800, 600)], dense_pts=0)


def test_tiny_scene_returns_floor():
    b = compute_budget(
        gpu=GPU_24GB, image_sizes=[(640, 480)], dense_pts=200,
    )
    assert b.target_splats == DEFAULT_TARGET_FLOOR


def test_will_be_undersized_flag():
    b = compute_budget(
        gpu=GPU_24GB,
        image_sizes=[(8000, 6000)] * 400,
        dense_pts=12_000_000,
        quality_preset="Maximum",
    )
    assert b.will_be_undersized is True


def test_constants_used_consistently():
    """Sanity: the public constants are the ones the math actually uses."""
    cap_default = compute_hard_cap_splats(24 * GB)
    cap_explicit = compute_hard_cap_splats(
        24 * GB,
        safety=DEFAULT_VRAM_SAFETY,
        fixed_overhead_bytes=DEFAULT_FIXED_OVERHEAD_BYTES,
        per_splat_bytes=DEFAULT_PER_SPLAT_BYTES,
    )
    assert cap_default == cap_explicit


def test_mixed_camera_sizes_per_camera_downscale():
    """Sony Alpha (8000x6000) + GoPro (3840x2160) get independent downscale factors."""
    b = compute_budget(
        gpu=GPUInfo("RTX A5000", 24 * GB),
        image_sizes=[(8000, 6000)] * 5 + [(3840, 2160)] * 10,
        dense_pts=500_000,
        quality_preset="Auto",
    )
    assert len(b.downscale_per_camera) == 15
    side = b.image_max_side  # whatever side actually fits the training estimate
    # Each camera is independently scaled so its longest edge lands at `side`.
    # Sony (8000px longest) gets a more aggressive factor than GoPro (3840px).
    assert all(
        f == pytest.approx(side / 8000, rel=0.01) for f in b.downscale_per_camera[:5]
    )
    assert all(
        f == pytest.approx(side / 3840, rel=0.01) for f in b.downscale_per_camera[5:]
    )
    # Per-camera factors are genuinely different (the whole point of per-camera).
    assert b.downscale_per_camera[0] < b.downscale_per_camera[5]
    # Global downscale_factor is the smallest (Sony's, since 8000 >> side).
    assert b.downscale_factor == pytest.approx(side / 8000, rel=0.01)


# ---------------------------------------------------------------------------
# effective_vram_safety — adaptive reserve (absolute floor + ceiling)
# ---------------------------------------------------------------------------

def test_effective_safety_small_card_reserves_more():
    """8 GB card: a flat 8% reserve (0.64 GB) is thinner than the CUDA
    context alone; the absolute 1.2 GB floor must kick in."""
    eff = effective_vram_safety(8 * GB)
    assert eff == pytest.approx(1.0 - 1.2 / 8.0)
    assert eff < DEFAULT_VRAM_SAFETY


def test_effective_safety_midrange_matches_base():
    """24 GB: 8% = 1.92 GB is inside [1.2, 4] GB -> unchanged."""
    assert effective_vram_safety(24 * GB) == pytest.approx(DEFAULT_VRAM_SAFETY)


def test_effective_safety_huge_card_caps_reserve():
    """80 GB card: 8% would idle 6.4 GB; reserve is capped at 4 GB."""
    eff = effective_vram_safety(80 * GB)
    assert eff == pytest.approx(1.0 - 4.0 / 80.0)
    assert eff > DEFAULT_VRAM_SAFETY


def test_effective_safety_honors_explicit_conservative_base():
    """An explicitly conservative fraction (< 0.9) is never loosened."""
    assert effective_vram_safety(24 * GB, 0.5) == pytest.approx(0.5)


def test_hard_cap_rejects_4gb_gpu():
    """4 GB after the 1.2 GB reserve leaves < 3 GB fixed overhead ->
    training is a guaranteed OOM; refuse honestly instead."""
    with pytest.raises(ValueError, match="GPU too small"):
        compute_hard_cap_splats(4 * GB)


def test_hard_cap_works_on_6gb_gpu():
    cap = compute_hard_cap_splats(6 * GB)
    assert cap > 1_000_000  # (6*0.8 - 3) GB / 1280 B ~= 1.4M


# ---------------------------------------------------------------------------
# target splats — floor vs cap, coverage saturation
# ---------------------------------------------------------------------------

def test_target_floor_never_exceeds_vram_cap():
    """Historically the 500k floor was applied AFTER the VRAM clip, so a tiny
    GPU could be promised more splats than fit."""
    target, _ = compute_target_splats(
        dense_pts=100, total_megapixels=0.1, n_cameras=1,
        hard_cap_splats=400_000,
    )
    assert target <= int(400_000 * DEFAULT_TARGET_CAP_RATIO)


def test_coverage_saturates_beyond_500_cameras():
    huge_cap = 10**9  # no clipping
    t500, _ = compute_target_splats(
        dense_pts=1, total_megapixels=0.0, n_cameras=500, hard_cap_splats=huge_cap,
    )
    t3000, _ = compute_target_splats(
        dense_pts=1, total_megapixels=0.0, n_cameras=3000, hard_cap_splats=huge_cap,
    )
    assert t500 == 500 * COVERAGE_SPLATS_PER_CAMERA  # linear up to 500
    assert t3000 > t500                               # still monotonic
    assert t3000 < 3000 * COVERAGE_SPLATS_PER_CAMERA  # but sub-linear past 500


def test_coverage_linear_below_saturation():
    huge_cap = 10**9
    t400, _ = compute_target_splats(
        dense_pts=1, total_megapixels=0.0, n_cameras=400, hard_cap_splats=huge_cap,
    )
    assert t400 == 400 * COVERAGE_SPLATS_PER_CAMERA


# ---------------------------------------------------------------------------
# iteration scaling — smooth density curve (no cliffs)
# ---------------------------------------------------------------------------

def test_density_factor_no_cliff_at_5k_pts_per_cam():
    """The old step function jumped 30% between 4 999 and 5 001 pts/cam."""
    lo = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 4_900)
    hi = scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * 5_100)
    assert abs(lo - hi) <= 1000  # at most one rounding quantum apart


def test_density_factor_monotonic_nonincreasing():
    ppcs = [1_000, 3_000, 6_000, 9_000, 15_000, 30_000, 45_000, 70_000]
    vals = [
        scale_iterations_for_scene(40_000, n_cameras=150, dense_pts=150 * p)
        for p in ppcs
    ]
    assert vals == sorted(vals, reverse=True)


def test_density_factor_endpoints_match_old_extremes():
    # <= 2k pts/cam -> 1.3x, >= 60k -> 0.9x (150 cams so cam_factor == 1).
    assert scale_iterations_for_scene(40_000, 150, 150 * 1_000) == 52_000
    assert scale_iterations_for_scene(40_000, 150, 150 * 70_000) == 36_000


# ---------------------------------------------------------------------------
# compute_max_splats_for_image — inverse of the VRAM estimator
# ---------------------------------------------------------------------------

def test_max_splats_for_image_is_consistent_with_fits():
    for vram in (6 * GB, 8 * GB, 24 * GB, 48 * GB):
        for (w, h) in ((800, 600), (1600, 1200), (3200, 2400)):
            s = compute_max_splats_for_image(vram, w, h)
            if s > 0:
                assert fits_in_vram(vram, s, w, h)
                # +2% must no longer fit (it is genuinely the maximum-ish).
                assert not fits_in_vram(vram, int(s * 1.02) + 1000, w, h)


def test_max_splats_for_image_zero_when_image_alone_too_big():
    # 6 GB usable ~4.8 GB minus 3 GB fixed: a 48 MP training image (28.8 GB
    # of per-pixel buffers) cannot fit at any splat count.
    assert compute_max_splats_for_image(6 * GB, 8000, 6000) == 0


# ---------------------------------------------------------------------------
# compute_budget — joint (splats x resolution) solve
# ---------------------------------------------------------------------------

def test_small_scene_on_24gb_keeps_full_recommended_resolution():
    """The old code sized the image against the theoretical max splat count
    (0.87 * hard_cap) even when the scene only wanted a fraction of it,
    needlessly downscaling small scenes. The joint solve must keep the full
    GPU-class recommended side when the actual target fits."""
    b = compute_budget(
        gpu=GPU_24GB,
        image_sizes=[(8000, 6000)] * 10,
        dense_pts=50_000,
        quality_preset="Auto",
    )
    assert b.image_max_side == recommended_max_image_side(24 * GB)  # 3200
    assert b.downscale_factor == pytest.approx(3200 / 8000, rel=0.01)
    assert not b.will_be_undersized


def test_explicit_oversized_max_image_side_is_stepped_down_to_fit():
    """A user/config-provided max_image_side used to bypass the VRAM fit
    check entirely -> guaranteed OOM. It must now act as a ceiling only."""
    b = compute_budget(
        gpu=GPU_24GB,
        image_sizes=[(8000, 6000)] * 100,
        dense_pts=1_000_000,
        max_image_side=8000,
    )
    assert b.image_max_side < 8000
    tw = int(8000 * b.downscale_per_camera[0])
    th = int(6000 * b.downscale_per_camera[0])
    assert fits_in_vram(24 * GB, b.target_splats, tw, th)
    assert any("stepped down" in n for n in b.notes)


def test_8gb_huge_scene_applies_resolution_floor_trade():
    """On small cards a VRAM-clipped scene used to crush the image side to
    ~1000px while maxing splats. Trading a slice of splats must keep the
    training resolution at RESOLUTION_FLOOR_SIDE."""
    b = compute_budget(
        gpu=GPUInfo("RTX 3070ish", 8 * GB),
        image_sizes=[(4000, 3000)] * 200,
        dense_pts=1_000_000,
    )
    assert b.image_max_side == RESOLUTION_FLOOR_SIDE
    assert b.target_splats >= DEFAULT_TARGET_FLOOR
    assert any("resolution floor" in n for n in b.notes)
    tw = int(4000 * b.downscale_per_camera[0])
    th = int(3000 * b.downscale_per_camera[0])
    assert fits_in_vram(8 * GB, b.target_splats, tw, th)


def test_6gb_sony_scene_still_produces_viable_budget():
    """6 GB + 48 MP photos: splat budget shrinks, resolution floor holds,
    and the final combo fits."""
    b = compute_budget(
        gpu=GPUInfo("RTX 2060", 6 * GB),
        image_sizes=[(8000, 6000)] * 300,
        dense_pts=1_000_000,
    )
    assert b.target_splats >= MIN_VIABLE_SPLATS
    assert b.image_max_side >= 800
    tw = int(8000 * b.downscale_per_camera[0])
    th = int(6000 * b.downscale_per_camera[0])
    assert fits_in_vram(6 * GB, b.target_splats, tw, th)


def test_4gb_gpu_budget_raises_gpu_too_small():
    with pytest.raises(ValueError, match="GPU too small"):
        compute_budget(
            gpu=GPUInfo("GTX 1650", 4 * GB),
            image_sizes=[(1920, 1080)] * 20,
            dense_pts=100_000,
        )


def test_zero_dimension_image_raises():
    with pytest.raises(ValueError, match="positive width and height"):
        compute_budget(
            gpu=GPU_24GB, image_sizes=[(0, 1080)], dense_pts=1000,
        )


def test_city_scale_3000_cameras_on_48gb():
    """City scene: iterations clamp at 2x, target clips to the VRAM cap,
    and the chosen combo fits."""
    b = compute_budget(
        gpu=GPU_48GB,
        image_sizes=[(3840, 2160)] * 3000,
        dense_pts=1_000_000,
        quality_preset="Auto",
    )
    assert b.iterations == 80_000  # 2.0x clamp on the 40k base
    assert b.target_splats == int(b.hard_cap_splats * DEFAULT_TARGET_CAP_RATIO)
    assert b.will_be_undersized
    tw = int(3840 * max(b.downscale_per_camera))
    th = int(2160 * max(b.downscale_per_camera))
    assert fits_in_vram(48 * GB, b.target_splats, tw, th)


@pytest.mark.parametrize("vram_gb", [6, 8, 12, 16, 24, 48])
@pytest.mark.parametrize(
    "scene",
    [
        ("small", [(1920, 1080)] * 20, 100_000),
        ("typical", [(4000, 3000)] * 80, 1_500_000),
        ("sony", [(8000, 6000)] * 300, 1_000_000),
        ("video", [(3840, 2160)] * 1500, 2_000_000),
        ("mixed", [(8000, 6000)] * 5 + [(3840, 2160)] * 10, 500_000),
    ],
    ids=lambda s: s[0] if isinstance(s, tuple) else s,
)
def test_budget_fit_invariant_grid(vram_gb, scene):
    """For every (GPU, scene) combo the returned budget's target splats and
    largest training image must pass the training-VRAM fit — no exceptions.
    This is the anti-OOM contract of the whole module."""
    _name, sizes, dense = scene
    vram = vram_gb * GB
    b = compute_budget(
        gpu=GPUInfo(f"{vram_gb}GB", vram), image_sizes=sizes, dense_pts=dense,
    )
    # Largest training image implied by the per-camera factors.
    tw, th = max(
        ((int(w * ds), int(h * ds)) for (w, h), ds in zip(sizes, b.downscale_per_camera)),
        key=lambda p: p[0] * p[1],
    )
    assert fits_in_vram(vram, b.target_splats, tw, th)
    assert b.target_splats >= MIN_VIABLE_SPLATS
    assert b.image_max_side >= 640  # never collapses to nothing
    assert 0 < b.iterations
    assert len(b.downscale_per_camera) == len(sizes)
    assert all(0 < f <= 1.0 for f in b.downscale_per_camera)
