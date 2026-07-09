"""Per-scene splat budget + image-downscale heuristic.

The point of this module is to answer three questions before training starts:

1. **How many splats can this GPU support?** The optimizer's per-splat
   training footprint (params + grads + Adam moments + MCMC relocate scratch)
   is about ~1.2 KB at SH degree 3. Rasterizer scratch + image tensors add
   a roughly fixed ~3 GB overhead. So::

       usable          = total_vram * effective_safety - fixed_overhead
       hard_cap_splats = usable / per_splat_bytes

   ``effective_vram_safety`` adapts the reserve to the card instead of a flat
   8%: small cards keep an absolute >= 1.2 GB reserve (CUDA context +
   allocator fragmentation don't shrink with the card — a flat 8% of 8 GB is
   only 0.64 GB and OOMs), while huge cards cap the reserve at 4 GB so an
   80 GB H100 doesn't idle 6+ GB.

2. **How many splats does this scene want?** Whichever scene-complexity
   signal is strongest wins::

       geom     = 12 * dense_pts                     # MCMC subdivides each photogrammetry pt
       texture  = 300_000 * sqrt(total_megapixels)   # sub-linear in MP
       coverage = 50_000 * effective_cameras         # saturates past 500 cams
       target   = clip(max(geom, texture, coverage),
                       lo=min(500_000, vram_cap), hi=0.87 * hard_cap_splats)

   Coverage saturates past ``COVERAGE_SATURATION_CAMERAS`` because heavily
   overlapping video/drone frames stop adding new surface (and >500-camera
   scenes are block-partitioned anyway). The floor never overrides the VRAM
   cap — a 500k floor on a 5 GB card must not promise more than fits.

3. **Joint (splats x resolution) fit.** The target splat count and the
   per-camera image downscale are solved *together* against the training
   VRAM estimate: the image side starts at the GPU-class recommendation
   (``_VRAM_IMAGE_SIDE_TABLE``) and is stepped down only as far as the
   scene's *actual* target requires — not the theoretical VRAM maximum — so
   small scenes on big cards keep full resolution. When a VRAM-clipped scene
   would push the training resolution below ``RESOLUTION_FLOOR_SIDE``,
   splats are traded for pixels instead (perceived quality loses more from
   sub-1200px training images than from the last ~10-25% of splat count).
   The returned (target_splats, largest training image) combo is guaranteed
   to pass ``fits_in_vram`` — or ``compute_budget`` raises.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence


# ---------------------------------------------------------------------------
# Constants (tunable; mirror trainer/config.yaml defaults)
# ---------------------------------------------------------------------------

# Base fraction for torch.cuda.set_per_process_memory_fraction at trainer
# startup. The *effective* fraction is adapted per-card; see
# effective_vram_safety().
DEFAULT_VRAM_SAFETY = 0.92
# Absolute bounds on the VRAM reserve implied by (1 - safety):
#   * floor — CUDA context + allocator fragmentation is ~1 GB regardless of
#     card size; a fractional reserve on an 8 GB card would be far too small.
#   * ceiling — a fractional reserve on a 80-96 GB card would idle 6-8 GB;
#     nothing about fragmentation scales that far.
# The ceiling only applies near-default safety (>= 0.9); an explicitly
# conservative caller-provided fraction is honored as-is.
MIN_VRAM_RESERVE_BYTES = 1_200_000_000
MAX_VRAM_RESERVE_BYTES = 4_000_000_000
# Fixed overhead independent of splat count: rasterizer tiles + image batch +
# PyTorch/runtime scratch. Empirically ~2.5-3.5 GB; we budget 3.0 GB.
DEFAULT_FIXED_OVERHEAD_BYTES = 3_000_000_000
# Per-splat training footprint at SH degree 3 (params + grads + Adam + MCMC).
# ~236 B params + ~236 B grads + ~472 B Adam m/v + ~336 B scratch = ~1.28 KB.
DEFAULT_PER_SPLAT_BYTES = 1280
# Floor on target splat count: never train an under-populated scene.
# (Clamped to the VRAM cap on tiny GPUs — fit always wins over the floor.)
DEFAULT_TARGET_FLOOR = 500_000
# Fraction of hard_cap reserved as relocate headroom.
DEFAULT_TARGET_CAP_RATIO = 0.87
# Image side cap (longest dim, pixels). Above this, we downscale per-job.
DEFAULT_MAX_IMAGE_SIDE = 2000
# Coverage signal: splats per camera; saturates past the block-partition
# threshold because heavily overlapping captures stop adding new surface.
COVERAGE_SPLATS_PER_CAMERA = 50_000
COVERAGE_SATURATION_CAMERAS = 500
# Joint-fit resolution floor: when VRAM pressure would force the training
# image side below this, trade splats for pixels instead (as long as at
# least DEFAULT_TARGET_FLOOR splats survive the trade).
RESOLUTION_FLOOR_SIDE = 1200
# Below this splat count no scene can look acceptable at any resolution;
# compute_budget refuses rather than shipping a doomed run.
MIN_VIABLE_SPLATS = 100_000

# VRAM thresholds (bytes) → recommended max image side.
# 24 GB (A5000/RTX 4090) bumped to 2800 for Sony Alpha 50 MP quality.
_VRAM_IMAGE_SIDE_TABLE: list[tuple[int, int]] = [
    (48_000_000_000, 4096),   # A6000 / H100 — near-full-res Sony Alpha
    (24_000_000_000, 3200),   # A5000 / RTX 4090 — aggressive; OOM retry drops to 2400
    (16_000_000_000, 2600),   # RTX 4060 Ti 16 GB class
    (12_000_000_000, 2000),   # RTX 3060 12 GB class
    (0,              1600),   # 8-10 GB consumer cards
]

# Quality-preset multipliers. UI exposes only "Auto" / "Maximum".
QUALITY_ITERATIONS = {"Auto": 40_000, "Maximum": 100_000}
QUALITY_TARGET_MULT = {"Auto": 1.0, "Maximum": 1.35}

# Overlap-density → iteration-factor curve, piecewise-linear in pts/camera.
# Replaces the old hard steps at 5k/30k (a 2-point density change used to
# swing iterations by 30%). Endpoints match the old extremes: very sparse
# captures (<= 2k pts/cam) get +30% to converge, very dense (>= 60k) -10%.
_DENSITY_FACTOR_KNOTS: list[tuple[float, float]] = [
    (2_000.0, 1.3),
    (8_000.0, 1.0),
    (25_000.0, 1.0),
    (60_000.0, 0.9),
]


# ---------------------------------------------------------------------------
# Inputs / outputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GPUInfo:
    """Minimal snapshot of the GPU; lets tests inject without importing torch."""
    name: str
    total_vram_bytes: int


@dataclass
class Budget:
    # GPU
    gpu: GPUInfo
    hard_cap_splats: int                # absolute ceiling from VRAM
    # Scene signals
    n_cameras: int
    total_megapixels: float
    dense_pts: int
    # Decisions
    target_splats: int                  # what we'll tell MCMCStrategy as cap_max
    iterations: int                     # total training iterations
    image_max_side: int                 # per-job image side cap (pixels)
    downscale_factor: float             # factor of the LARGEST image, i.e. the
                                        # MIN (most aggressive) of all per-camera
                                        # factors; 1.0 = full-res. Display only —
                                        # training uses downscale_per_camera.
    quality_preset: str
    downscale_per_camera: list[float] = field(default_factory=list)  # per-camera downscale factors
    notes: list[str] = field(default_factory=list)

    @property
    def will_be_undersized(self) -> bool:
        """True if the scene complexity exceeds the VRAM budget."""
        return any("exceeds VRAM budget" in n for n in self.notes)


# ---------------------------------------------------------------------------
# VRAM detection (mockable)
# ---------------------------------------------------------------------------

def detect_gpu() -> Optional[GPUInfo]:
    """Return GPU info via torch, or None if torch+CUDA is unavailable.

    Pure side-effect-free helper. Tests inject GPUInfo directly via
    ``compute_budget(..., gpu=...)`` and never need this.
    """
    try:
        import torch  # type: ignore
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return GPUInfo(name=props.name, total_vram_bytes=int(props.total_memory))


# ---------------------------------------------------------------------------
# Math (pure)
# ---------------------------------------------------------------------------

def effective_vram_safety(
    total_vram_bytes: int,
    base_safety: float = DEFAULT_VRAM_SAFETY,
) -> float:
    """Adapt the usable-VRAM fraction to the card size.

    ``base_safety`` expresses a *fractional* reserve (default 8%), but the
    real fixed costs (CUDA context, cudnn workspaces, allocator
    fragmentation) are roughly absolute. So the implied reserve is clamped:

    * never below ``MIN_VRAM_RESERVE_BYTES`` (1.2 GB) — protects 8-12 GB
      cards where 8% would be dangerously thin;
    * never above ``MAX_VRAM_RESERVE_BYTES`` (4 GB) when ``base_safety`` is
      near the default — stops 80+ GB cards idling capacity. An explicitly
      conservative caller fraction (< 0.9) is honored unclamped.

    Returns the effective fraction in [0, 1). May return 0.0 for degenerate
    tiny GPUs (callers then fail with a clear "GPU too small" error).
    """
    if total_vram_bytes <= 0:
        return 0.0
    reserve = total_vram_bytes * (1.0 - base_safety)
    reserve = max(reserve, MIN_VRAM_RESERVE_BYTES)
    if base_safety >= 0.9:
        reserve = min(reserve, MAX_VRAM_RESERVE_BYTES)
        reserve = max(reserve, MIN_VRAM_RESERVE_BYTES)
    if reserve >= total_vram_bytes:
        return 0.0
    return 1.0 - reserve / total_vram_bytes


def compute_hard_cap_splats(
    total_vram_bytes: int,
    *,
    safety: float = DEFAULT_VRAM_SAFETY,
    fixed_overhead_bytes: int = DEFAULT_FIXED_OVERHEAD_BYTES,
    per_splat_bytes: int = DEFAULT_PER_SPLAT_BYTES,
) -> int:
    """Maximum splats that fit in VRAM at SH=3, given the constants above.

    Raises ValueError if the GPU is too small to hold even the fixed overhead
    (after the adaptive reserve — see :func:`effective_vram_safety`).
    """
    eff = effective_vram_safety(total_vram_bytes, safety)
    usable = total_vram_bytes * eff - fixed_overhead_bytes
    if usable <= 0:
        raise ValueError(
            f"GPU too small: {total_vram_bytes / 1e9:.1f} GB VRAM after "
            f"{eff:.0%} effective safety leaves no room beyond "
            f"{fixed_overhead_bytes / 1e9:.1f} GB overhead."
        )
    return int(usable // per_splat_bytes)


def compute_target_splats(
    dense_pts: int,
    total_megapixels: float,
    n_cameras: int,
    hard_cap_splats: int,
    *,
    cap_ratio: float = DEFAULT_TARGET_CAP_RATIO,
    floor: int = DEFAULT_TARGET_FLOOR,
    quality_mult: float = 1.0,
) -> tuple[int, bool]:
    """Choose target_splats from scene-complexity signals.

    Returns (target_splats, scene_exceeds_budget). The second value is True
    when the "natural" target was clipped by the VRAM cap — i.e. the scene
    wants more splats than the GPU can hold.

    The coverage signal saturates past ``COVERAGE_SATURATION_CAMERAS``:
    beyond ~500 cameras the views overlap heavily (video / drone orbits) and
    each extra frame adds sub-linear new surface, so it counts as
    ``(n - 500) ** 0.75`` extra cameras. The floor is clamped to the VRAM cap
    so a tiny GPU is never promised more splats than fit.
    """
    if dense_pts < 0 or total_megapixels < 0 or n_cameras < 0:
        raise ValueError("dense_pts / total_megapixels / n_cameras must all be non-negative")
    if hard_cap_splats <= 0:
        raise ValueError(f"hard_cap_splats must be positive; got {hard_cap_splats}")

    geom = 12 * dense_pts
    texture = int(300_000 * math.sqrt(max(total_megapixels, 0.0)))
    if n_cameras <= COVERAGE_SATURATION_CAMERAS:
        effective_cams = float(n_cameras)
    else:
        effective_cams = (
            COVERAGE_SATURATION_CAMERAS
            + (n_cameras - COVERAGE_SATURATION_CAMERAS) ** 0.75
        )
    coverage = int(COVERAGE_SPLATS_PER_CAMERA * effective_cams)
    natural = max(geom, texture, coverage)
    natural_with_quality = int(natural * quality_mult)

    cap = int(hard_cap_splats * cap_ratio)
    exceeded = natural_with_quality > cap
    target = min(natural_with_quality, cap)
    # Floor never overrides the VRAM cap: fit always wins.
    target = max(target, min(floor, cap))
    return target, exceeded


def _overlap_density_factor(pts_per_cam: float) -> float:
    """Piecewise-linear iteration factor from capture overlap density.

    Sparse captures need more iterations to converge; very dense captures
    can shave some. Smooth (no cliffs): a scene at 4 999 pts/cam and one at
    5 001 pts/cam get essentially the same schedule.
    """
    knots = _DENSITY_FACTOR_KNOTS
    if pts_per_cam <= knots[0][0]:
        return knots[0][1]
    if pts_per_cam >= knots[-1][0]:
        return knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if pts_per_cam <= x1:
            t = (pts_per_cam - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return 1.0  # unreachable


def scale_iterations_for_scene(
    base_iterations: int,
    n_cameras: int,
    dense_pts: int,
    *,
    ref_cameras: int = 150,
    min_factor: float = 0.5,
    max_factor: float = 2.0,
) -> int:
    """Scale the preset iteration count to scene size + capture density.

    The fixed presets (40k Auto / 100k Maximum) are calibrated at the
    reference scale of ``ref_cameras`` (150). This applies an *additive* layer
    on top of them — the preset constants in ``QUALITY_ITERATIONS`` are never
    mutated. Two independent signals are multiplied then clamped:

    * **Camera count** — convergence time grows with the number of views.
      ``sqrt(n_cameras / ref_cameras)`` scales sub-linearly so a 3000-camera
      drone set asks for more iterations without exploding to 200k.
    * **Overlap density** (``dense_pts / n_cameras``) — a Metashape proxy for
      capture quality, mapped through a smooth piecewise-linear curve
      (``_DENSITY_FACTOR_KNOTS``): <= 2k pts/cam → +30%, 8k-25k → neutral,
      >= 60k → -10%, linear in between (no step discontinuities).

    The product is clamped to ``[min_factor, max_factor] × base_iterations`` so
    no scene over- or under-trains wildly, then rounded to the nearest 1000.
    """
    if base_iterations <= 0:
        return 0
    n_cameras = max(int(n_cameras), 1)
    cam_factor = math.sqrt(n_cameras / float(ref_cameras))

    pts_per_cam = max(int(dense_pts), 0) / n_cameras
    density_factor = _overlap_density_factor(pts_per_cam)

    factor = max(min_factor, min(max_factor, cam_factor * density_factor))
    scaled = base_iterations * factor
    return max(1000, int(round(scaled / 1000.0)) * 1000)


def recommended_max_image_side(total_vram_bytes: int) -> int:
    """Pick max_image_side from the GPU's VRAM class."""
    for threshold, side in _VRAM_IMAGE_SIDE_TABLE:
        if total_vram_bytes >= threshold:
            return side
    return _VRAM_IMAGE_SIDE_TABLE[-1][1]


def compute_image_downscale(
    longest_side_px: int,
    *,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
) -> tuple[int, float]:
    """Decide a per-job image downscale.

    Returns (max_side_used, downscale_factor). downscale_factor of 1.0 means
    "use full resolution"; 0.5 means "halve both axes".
    """
    if longest_side_px <= 0:
        raise ValueError(f"longest_side_px must be positive; got {longest_side_px}")
    if longest_side_px <= max_image_side:
        return longest_side_px, 1.0
    factor = max_image_side / longest_side_px
    return max_image_side, factor


# ---------------------------------------------------------------------------
# VRAM estimation — predict whether a (splats, resolution) combo fits
# ---------------------------------------------------------------------------

# Rasterizer per-pixel cost. The previous value (250) was an *inference*-only
# estimate and badly underestimated the *training* peak, which is what we must
# budget for — every shipped image OOM'd a card the estimator said was fine.
#
# During the backward pass gsplat keeps, per rendered pixel: the RGB+D output
# and its gradient, per-pixel alpha accumulation + its gradient, the last-
# contributor index, and the saved transmittance buffers — on top of the
# forward render targets and the multiscale/antialiased intermediates this
# pipeline also allocates.  Measured peak for RGB+D + antialiased training is
# ~500-700 B/px; we budget 600.
PER_PIXEL_BYTES = 600

# The tile-intersection list scales with both image area and splat density:
# more splats means more (tile, gaussian) pairs, each ~8 bytes (a sorted key +
# id).  Budget a small per-(pixel * Msplat) term so high-splat-count + high-res
# combos — exactly what OOMs in production — are predicted to OOM here too.
PER_PIXEL_PER_MSPLAT_BYTES = 12  # bytes per pixel per million splats


def estimate_vram_bytes(
    target_splats: int,
    image_w: int,
    image_h: int,
    *,
    per_splat_bytes: int = DEFAULT_PER_SPLAT_BYTES,
    fixed_overhead_bytes: int = DEFAULT_FIXED_OVERHEAD_BYTES,
    per_pixel_bytes: int = PER_PIXEL_BYTES,
) -> int:
    """Estimate peak GPU memory for *training* with the given parameters.

    Three terms:
      * ``splat_mem`` — params + grads + Adam moments + MCMC scratch per splat.
      * ``image_mem`` — rasterizer forward+backward per-pixel buffers.
      * ``intersect_mem`` — tile-intersection lists, which grow with both the
        pixel count and the splat density (more splats → more tile overlaps).
    """
    n_pixels = image_w * image_h
    splat_mem = target_splats * per_splat_bytes
    image_mem = n_pixels * per_pixel_bytes
    intersect_mem = int(n_pixels * (target_splats / 1_000_000.0) * PER_PIXEL_PER_MSPLAT_BYTES)
    return fixed_overhead_bytes + splat_mem + image_mem + intersect_mem


def fits_in_vram(
    total_vram_bytes: int,
    target_splats: int,
    image_w: int,
    image_h: int,
    *,
    safety: float = DEFAULT_VRAM_SAFETY,
    fixed_overhead_bytes: int = DEFAULT_FIXED_OVERHEAD_BYTES,
    per_splat_bytes: int = DEFAULT_PER_SPLAT_BYTES,
    per_pixel_bytes: int = PER_PIXEL_BYTES,
) -> bool:
    """Return True if the estimated VRAM usage fits within the safety budget."""
    estimated = estimate_vram_bytes(
        target_splats, image_w, image_h,
        per_splat_bytes=per_splat_bytes,
        fixed_overhead_bytes=fixed_overhead_bytes,
        per_pixel_bytes=per_pixel_bytes,
    )
    available = int(total_vram_bytes * effective_vram_safety(total_vram_bytes, safety))
    return estimated <= available


def compute_max_splats_for_image(
    total_vram_bytes: int,
    image_w: int,
    image_h: int,
    *,
    safety: float = DEFAULT_VRAM_SAFETY,
    fixed_overhead_bytes: int = DEFAULT_FIXED_OVERHEAD_BYTES,
    per_splat_bytes: int = DEFAULT_PER_SPLAT_BYTES,
    per_pixel_bytes: int = PER_PIXEL_BYTES,
) -> int:
    """Invert :func:`estimate_vram_bytes` for splat count.

    The largest splat count guaranteed to pass :func:`fits_in_vram` at the
    given training-image resolution. Returns 0 when even the image alone
    doesn't fit the budget.
    """
    n_pixels = max(int(image_w) * int(image_h), 0)
    available = int(total_vram_bytes * effective_vram_safety(total_vram_bytes, safety))
    budget = available - fixed_overhead_bytes - n_pixels * per_pixel_bytes
    if budget <= 0:
        return 0
    per_splat_total = per_splat_bytes + n_pixels * PER_PIXEL_PER_MSPLAT_BYTES / 1e6
    return int(budget / per_splat_total)


def find_max_image_side_that_fits(
    total_vram_bytes: int,
    target_splats: int,
    image_sizes: list[tuple[int, int]],
    *,
    safety: float = DEFAULT_VRAM_SAFETY,
    fixed_overhead_bytes: int = DEFAULT_FIXED_OVERHEAD_BYTES,
    per_splat_bytes: int = DEFAULT_PER_SPLAT_BYTES,
    min_side: int = 800,
) -> int:
    """Binary search for the largest max_image_side that fits in VRAM.

    Tests the largest training image (after downscale) against the VRAM budget.
    Returns max_image_side in pixels. NOTE: if *no* side >= ``min_side`` fits,
    ``min_side`` is returned anyway — callers must re-check the result with
    :func:`fits_in_vram` (``compute_budget`` does, and falls back to shrinking
    the splat budget via :func:`compute_max_splats_for_image`).
    """
    longest_orig = max(max(w, h) for w, h in image_sizes) if image_sizes else 1600
    lo, hi = min_side, longest_orig

    while lo < hi:
        mid = (lo + hi + 1) // 2
        # Compute the largest training image at this max_side
        max_w, max_h = 0, 0
        for w, h in image_sizes:
            longest = max(w, h)
            ds = min(1.0, mid / longest) if longest > mid else 1.0
            tw, th = int(w * ds), int(h * ds)
            if tw * th > max_w * max_h:
                max_w, max_h = tw, th
        if fits_in_vram(
            total_vram_bytes, target_splats, max_w, max_h,
            safety=safety,
            fixed_overhead_bytes=fixed_overhead_bytes,
            per_splat_bytes=per_splat_bytes,
        ):
            lo = mid
        else:
            hi = mid - 1

    return lo


# ---------------------------------------------------------------------------
# Top-level: pull it all together
# ---------------------------------------------------------------------------

def compute_budget(
    *,
    gpu: GPUInfo,
    image_sizes: Sequence[tuple[int, int]],
    dense_pts: int,
    quality_preset: str = "Auto",
    max_image_side: Optional[int] = None,
    safety: float = DEFAULT_VRAM_SAFETY,
    fixed_overhead_bytes: int = DEFAULT_FIXED_OVERHEAD_BYTES,
    per_splat_bytes: int = DEFAULT_PER_SPLAT_BYTES,
) -> Budget:
    """Top-level: turn (gpu, parsed scene, init cloud) into a Budget.

    Jointly solves target_splats and image resolution against the training
    VRAM estimate (see module docstring, point 3). The returned combination
    of ``target_splats`` and the largest per-camera training image is
    guaranteed to pass :func:`fits_in_vram`.

    Args:
        gpu: result of ``detect_gpu()`` or an explicit mock.
        image_sizes: list of (width_px, height_px) per camera, as the parser
            returns in ``ParsedScene.image_sizes``.
        dense_pts: point count *after* voxel-downsample (from InitCloud.xyz).
        quality_preset: ``"Auto"`` or ``"Maximum"`` (see QUALITY_*).
        max_image_side: longest image edge after downscale. If None, picked
            automatically from the GPU's VRAM class. An explicit value is a
            *ceiling*: it is still stepped down if the VRAM fit demands it
            (with a note), never up.

    Raises:
        ValueError on unknown preset, empty image list, non-positive counts,
        or a GPU too small to fit MIN_VIABLE_SPLATS at any resolution.
    """
    if quality_preset not in QUALITY_ITERATIONS:
        raise ValueError(
            f"unknown quality preset {quality_preset!r}; "
            f"must be one of {sorted(QUALITY_ITERATIONS)}"
        )
    if not image_sizes:
        raise ValueError("image_sizes is empty; cannot compute budget")
    if dense_pts <= 0:
        raise ValueError(f"dense_pts must be positive; got {dense_pts}")
    sizes = [(int(w), int(h)) for w, h in image_sizes]
    if any(w <= 0 or h <= 0 for w, h in sizes):
        raise ValueError("every image_sizes entry must have positive width and height")

    n_cameras = len(sizes)
    longest_orig = max(max(w, h) for w, h in sizes)

    initial_side = (
        max_image_side if max_image_side is not None
        else recommended_max_image_side(gpu.total_vram_bytes)
    )
    if initial_side <= 0:
        raise ValueError(f"max_image_side must be positive; got {initial_side}")

    hard_cap = compute_hard_cap_splats(
        gpu.total_vram_bytes,
        safety=safety,
        fixed_overhead_bytes=fixed_overhead_bytes,
        per_splat_bytes=per_splat_bytes,
    )
    quality_mult = QUALITY_TARGET_MULT[quality_preset]
    fit_kw = dict(
        safety=safety,
        fixed_overhead_bytes=fixed_overhead_bytes,
        per_splat_bytes=per_splat_bytes,
    )

    def _per_camera_ds(side: int) -> list[float]:
        return [min(1.0, side / max(w, h)) for w, h in sizes]

    def _total_mp(per_cam: list[float]) -> float:
        return sum((w * ds) * (h * ds) for (w, h), ds in zip(sizes, per_cam)) / 1e6

    def _largest_train_image(side: int) -> tuple[int, int]:
        best = (1, 1)
        for w, h in sizes:
            ds = min(1.0, side / max(w, h))
            tw, th = max(int(w * ds), 1), max(int(h * ds), 1)
            if tw * th > best[0] * best[1]:
                best = (tw, th)
        return best

    def _target_at(side: int) -> tuple[int, bool, list[float], float]:
        per_cam = _per_camera_ds(side)
        total_mp = _total_mp(per_cam)
        t, ex = compute_target_splats(
            dense_pts=dense_pts,
            total_megapixels=total_mp,
            n_cameras=n_cameras,
            hard_cap_splats=hard_cap,
            quality_mult=quality_mult,
        )
        return t, ex, per_cam, total_mp

    notes: list[str] = []

    # --- Joint solve: shrink the image side only as far as the *actual*
    # target requires. Converges in <= 2 refinements because target is
    # non-increasing as the side shrinks (only the texture signal depends
    # on resolution).
    side = initial_side
    target, exceeded, per_cam, total_mp = _target_at(side)
    for _ in range(4):
        tw, th = _largest_train_image(side)
        if fits_in_vram(gpu.total_vram_bytes, target, tw, th, **fit_kw):
            break
        new_side = find_max_image_side_that_fits(
            gpu.total_vram_bytes, target, sizes, **fit_kw,
        )
        if new_side >= side:
            break  # cannot shrink further; splat-budget fallback below
        side = new_side
        target, exceeded, per_cam, total_mp = _target_at(side)

    tw, th = _largest_train_image(side)
    vram_limited = side < initial_side

    # --- Last resort: even the minimum image side leaves no room for the
    # target — shrink the splat budget itself so the combo is guaranteed
    # to fit (tiny-VRAM cards).
    if not fits_in_vram(gpu.total_vram_bytes, target, tw, th, **fit_kw):
        fitted = compute_max_splats_for_image(gpu.total_vram_bytes, tw, th, **fit_kw)
        if fitted < MIN_VIABLE_SPLATS:
            raise ValueError(
                f"GPU too small: {gpu.total_vram_bytes / 1e9:.1f} GB VRAM cannot fit "
                f"even {MIN_VIABLE_SPLATS / 1e6:.1f}M splats at {side}px training "
                f"resolution."
            )
        notes.append(
            f"Splat budget reduced from {target / 1e6:.2f}M to {fitted / 1e6:.2f}M so "
            f"training fits {gpu.total_vram_bytes / 1e9:.0f} GB VRAM at {side}px."
        )
        target = fitted
        exceeded = True
        vram_limited = True

    # --- Resolution floor: if the VRAM fit crushed the training resolution
    # below RESOLUTION_FLOOR_SIDE, trade splats for pixels — a sub-1200px
    # training image hurts perceived quality more than the last slice of
    # splat count. Only taken when at least DEFAULT_TARGET_FLOOR splats
    # survive the trade.
    if vram_limited and side < RESOLUTION_FLOOR_SIDE and longest_orig > side:
        want = min(RESOLUTION_FLOOR_SIDE, initial_side, longest_orig)
        if want > side:
            tw2, th2 = _largest_train_image(want)
            refit = compute_max_splats_for_image(gpu.total_vram_bytes, tw2, th2, **fit_kw)
            if refit >= DEFAULT_TARGET_FLOOR:
                new_target = min(target, refit)
                notes.append(
                    f"Applied resolution floor: traded splat budget "
                    f"({target / 1e6:.2f}M -> {new_target / 1e6:.2f}M) to keep training "
                    f"resolution at {want}px (VRAM fit alone allowed only {side}px)."
                )
                side = want
                target = new_target
                per_cam = _per_camera_ds(side)
                total_mp = _total_mp(per_cam)
                tw, th = _largest_train_image(side)

    if vram_limited:
        notes.append(
            f"max_image_side stepped down from {initial_side}px to {side}px so "
            f"{target / 1e6:.2f}M splats + the largest training image fit within "
            f"{gpu.total_vram_bytes / 1e9:.0f} GB VRAM."
        )

    side_used, downscale_factor = compute_image_downscale(
        longest_orig, max_image_side=side,
    )
    downscale_per_camera = per_cam

    base_iterations = QUALITY_ITERATIONS[quality_preset]
    iterations = scale_iterations_for_scene(base_iterations, n_cameras, dense_pts)

    if iterations != base_iterations:
        _ppc = dense_pts / max(n_cameras, 1)
        notes.append(
            f"Iterations auto-scaled to {iterations:,} (preset base "
            f"{base_iterations:,}) for {n_cameras} cameras at "
            f"{_ppc:,.0f} pts/camera."
        )
    if downscale_factor < 1.0:
        notes.append(
            f"Image longest side {longest_orig}px > cap {side}px; "
            f"downscaling from {longest_orig}px to {side}px per camera "
            f"(factor {downscale_factor:.3f} for the largest). "
            f"Final eval renders run at full resolution."
        )
    if exceeded:
        cap_splats = int(hard_cap * DEFAULT_TARGET_CAP_RATIO)
        suffix = "" if target >= cap_splats else ", further reduced by the image fit"
        notes.append(
            f"Scene complexity exceeds VRAM budget; target splats clipped to "
            f"{target / 1e6:.1f}M ({DEFAULT_TARGET_CAP_RATIO:.0%} of "
            f"{hard_cap / 1e6:.1f}M hard cap{suffix})."
        )

    return Budget(
        gpu=gpu,
        hard_cap_splats=hard_cap,
        n_cameras=n_cameras,
        total_megapixels=total_mp,
        dense_pts=dense_pts,
        target_splats=target,
        iterations=iterations,
        image_max_side=side_used,
        downscale_factor=downscale_factor,
        downscale_per_camera=downscale_per_camera,
        quality_preset=quality_preset,
        notes=notes,
    )
