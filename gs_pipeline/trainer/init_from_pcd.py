"""Load and voxel-downsample a Metashape dense ``.ply`` for GS initialization.

The trainer never feeds the raw dense cloud to the optimizer:

- Even a "small" Metashape dense cloud is often 10-50 million points; MCMC's
  init quality plateaus well below 1 M points (the strategy redistributes
  splats aggressively in the first ~5k iterations).
- Loading the raw cloud into VRAM during init costs memory we want available
  for training. We voxel-downsample on CPU first.

The downsample is a pure-NumPy voxel grid keyed on per-axis integer voxel
indices (no open3d dependency in CI), with adaptive voxel sizing that
*targets* ``target_max_points`` rather than merely capping it: the voxel
size grows by a density-predicted factor until the count fits, then a
geometric bisection refines it so the returned count lands in
``[TARGET_FILL_RATIO * target, target]``. This keeps sparse and dense scenes
equally well-represented instead of returning e.g. 200k points against a 1M
budget after a lucky doubling. Growth is bounded so a degenerate cloud
(e.g. a line) can't loop forever.

Robustness against dirty Metashape exports:

- Non-finite vertices (NaN/inf) are dropped at load with a warning.
- A *robust* AABB is computed from per-axis percentiles
  (``[p, 100-p]``, default p=0.1). ``InitCloud.scene_extent`` keeps the
  original raw-AABB-diagonal semantics (downstream LR/near-far consumers are
  unchanged), while ``InitCloud.robust_scene_extent`` resists the classic
  "three sky-bleed points inflate the extent 50x" failure. Use
  ``InitCloud.effective_extent()`` to prefer the robust value when set.
- Optional outlier trim (on by default): points outside the robust AABB
  expanded by ``trim_margin * robust_diagonal`` are removed *before*
  downsampling, so background noise doesn't consume voxel budget. The trim
  is bounded by ``MAX_TRIM_FRACTION`` — if it would remove more, it is
  skipped with a warning (never destroys subject detail).

Colors are kept (mean per voxel) and normalized to ``[0, 1]`` float32 — that's
the convention the trainer's init expects. If the PLY has no color, all points
get mid-gray (0.5) and ``has_color`` is False; colorless or near-constant-color
clouds log a warning telling the client to re-export with "Save point colors"
(gray init costs extra iterations to converge on appearance). Human-readable
warnings are also collected in ``InitCloud.warnings`` for UI surfacing.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from plyfile import PlyData

_log = logging.getLogger(__name__)

# Default ceiling on points handed to the trainer. Overridden by
# vram_adaptive_max_points() when GPU info is available.
DEFAULT_TARGET_MAX_POINTS = 1_000_000

# VRAM → max init points. Bigger GPU = keep more of the dense cloud.
_VRAM_INIT_POINTS_TABLE: list[tuple[int, int]] = [
    (48_000_000_000, 5_000_000),   # A6000 / H100: 5M init pts
    (24_000_000_000, 3_000_000),   # A5000 / RTX 4090: 3M init pts
    (16_000_000_000, 2_000_000),   # 16 GB class: 2M
    (12_000_000_000, 1_500_000),   # 12 GB class: 1.5M
    (0,              1_000_000),   # 8-10 GB: 1M (original default)
]


def vram_adaptive_max_points(total_vram_bytes: int) -> int:
    for vram_thresh, max_pts in _VRAM_INIT_POINTS_TABLE:
        if total_vram_bytes >= vram_thresh:
            return max_pts
    return DEFAULT_TARGET_MAX_POINTS


# robust_scene_extent / VOXEL_SIZE_FACTOR is the initial voxel edge length.
DEFAULT_VOXEL_SIZE_FACTOR = 1024.0
# Bound on adaptive voxel-size growth passes.
MAX_VOXEL_DOUBLE_ITERATIONS = 12
# After the growth pass fits, bisect the voxel size up to this many extra
# passes so the returned count fills the budget instead of undershooting.
MAX_VOXEL_REFINE_ITERATIONS = 8
# Refinement stops once count >= TARGET_FILL_RATIO * target_max_points.
TARGET_FILL_RATIO = 0.7
# Cap on the density-predicted voxel growth factor per pass.
MAX_VOXEL_GROWTH_FACTOR = 8.0

# Robust (percentile) AABB parameters.
DEFAULT_ROBUST_PERCENTILE = 0.1   # per-axis percentile band [p, 100 - p]
DEFAULT_TRIM_MARGIN = 0.05        # expand robust AABB by this * robust diagonal
MAX_TRIM_FRACTION = 0.05          # never trim more than this fraction of points
# Max per-channel color std below this => color carries ~no appearance signal.
COLOR_STD_WARN_THRESHOLD = 0.01


@dataclass
class InitCloud:
    xyz: np.ndarray            # (N, 3) float32 in the dense cloud's frame
    rgb: np.ndarray            # (N, 3) float32 in [0, 1]
    scene_extent: float        # RAW AABB diagonal (used for near/far plane; LR in train_mcmc)
    n_loaded: int              # finite point count as loaded, before trim/downsample
    voxel_size: float          # final voxel size used
    aabb_min: np.ndarray       # (3,) float32 — raw AABB (pre-trim)
    aabb_max: np.ndarray       # (3,) float32 — raw AABB (pre-trim)
    # --- fields with defaults (so external constructors, e.g. large_scene.subset_cloud,
    # --- keep working unchanged) ---
    robust_scene_extent: float = 0.0    # percentile-AABB diagonal; 0.0 = unset
    robust_aabb_min: Optional[np.ndarray] = None  # (3,) float32 percentile AABB
    robust_aabb_max: Optional[np.ndarray] = None  # (3,) float32 percentile AABB
    n_trimmed: int = 0         # points removed by the outlier trim
    has_color: bool = True     # False when the PLY had no color channels
    warnings: list[str] = field(default_factory=list)  # human-readable init warnings

    def effective_extent(self) -> float:
        """Robust extent when available, else the raw AABB diagonal.

        Downstream consumers (means LR, near/far planes) should prefer this —
        it is immune to a handful of sky-bleed outliers inflating the raw AABB.
        """
        if self.robust_scene_extent > 0.0 and math.isfinite(self.robust_scene_extent):
            return self.robust_scene_extent
        return self.scene_extent


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_downsample(
    ply_path: Path,
    *,
    target_max_points: int = DEFAULT_TARGET_MAX_POINTS,
    voxel_size_factor: float = DEFAULT_VOXEL_SIZE_FACTOR,
    fixed_voxel_size: Optional[float] = None,
    outlier_trim: bool = True,
    robust_percentile: float = DEFAULT_ROBUST_PERCENTILE,
    trim_margin: float = DEFAULT_TRIM_MARGIN,
) -> InitCloud:
    """Load a PLY, voxel-downsample, and return an InitCloud.

    Args:
        ply_path: path to a Metashape dense cloud PLY (ascii or binary).
        target_max_points: hard ceiling on the returned point count; the
            adaptive downsampler also *targets* it (returned count aims for
            ``>= TARGET_FILL_RATIO * target_max_points`` when the input has
            enough points).
        voxel_size_factor: initial voxel size is robust_scene_extent / this
            factor on the first pass. Ignored if ``fixed_voxel_size`` is given.
        fixed_voxel_size: pin the voxel size in world units (skips adaptive
            sizing). Useful for tests.
        outlier_trim: drop points outside the robust AABB expanded by
            ``trim_margin * robust_diagonal`` before downsampling. Bounded by
            ``MAX_TRIM_FRACTION``; skipped (with a warning) if it would
            remove more.
        robust_percentile: per-axis percentile ``p`` for the robust AABB
            (band ``[p, 100 - p]``).
        trim_margin: expansion of the robust AABB (fraction of its diagonal)
            when trimming.

    Raises:
        FileNotFoundError, ValueError on malformed PLY, missing vertices, or
        a fully degenerate (all points coincident) cloud.
    """
    xyz, rgb, has_color = _load_ply_xyz_rgb(ply_path)
    n_loaded = xyz.shape[0]
    if n_loaded == 0:
        raise ValueError(f"{ply_path}: 0 vertices loaded")

    warnings: list[str] = []

    # Raw AABB — semantics unchanged: this is the true extent of the loaded cloud.
    aabb_min = xyz.min(axis=0)
    aabb_max = xyz.max(axis=0)
    scene_extent = float(np.linalg.norm(aabb_max - aabb_min))
    if scene_extent <= 0.0 or not math.isfinite(scene_extent):
        raise ValueError(f"{ply_path}: degenerate AABB, scene_extent={scene_extent}")

    # Robust AABB from per-axis percentiles. Falls back to the raw AABB when
    # the percentile band is (near-)degenerate (e.g. >99.9% of points coincide).
    robust_min, robust_max = _robust_aabb(xyz, robust_percentile)
    robust_extent = float(np.linalg.norm(robust_max - robust_min))
    robust_degenerate = (
        not math.isfinite(robust_extent) or robust_extent < 1e-6 * scene_extent
    )
    if robust_degenerate:
        msg = (
            f"robust AABB degenerate (percentile band collapsed); "
            f"falling back to raw extent {scene_extent:.4g}"
        )
        _log.warning("%s: %s", ply_path, msg)
        warnings.append(msg)
        robust_min, robust_max = aabb_min.copy(), aabb_max.copy()
        robust_extent = scene_extent
    elif robust_extent < 0.5 * scene_extent:
        msg = (
            f"raw extent {scene_extent:.4g} is >2x the robust extent "
            f"{robust_extent:.4g} — the dense cloud likely contains far outliers "
            f"(sky bleed / background). Clean the cloud in Metashape before export."
        )
        _log.warning("%s: %s", ply_path, msg)
        warnings.append(msg)

    # Outlier trim: drop points far outside the robust AABB so background
    # noise doesn't consume voxel budget or skew the init distribution.
    n_trimmed = 0
    if outlier_trim and not robust_degenerate:
        margin = trim_margin * robust_extent
        lo = robust_min - margin
        hi = robust_max + margin
        keep = np.all((xyz >= lo) & (xyz <= hi), axis=1)
        n_out = int(n_loaded - keep.sum())
        if n_out > 0:
            if n_out > MAX_TRIM_FRACTION * n_loaded:
                msg = (
                    f"outlier trim would remove {n_out}/{n_loaded} points "
                    f"(> {MAX_TRIM_FRACTION:.0%}); skipping trim"
                )
                _log.warning("%s: %s", ply_path, msg)
                warnings.append(msg)
            else:
                xyz = xyz[keep]
                rgb = rgb[keep]
                n_trimmed = n_out
                _log.info("%s: trimmed %d outlier points (%.3f%%)",
                          ply_path, n_trimmed, 100.0 * n_trimmed / n_loaded)

    # Color diagnostics: gray init needs extra iterations to converge on
    # appearance — tell the client to re-export with colors.
    if not has_color:
        msg = (
            "dense cloud has no color data — Gaussians will initialize gray. "
            "Re-export from Metashape with 'Save point colors' checked."
        )
        _log.warning("%s: %s", ply_path, msg)
        warnings.append(msg)
    else:
        color_std = float(np.asarray(rgb, dtype=np.float64).std(axis=0).max())
        if color_std < COLOR_STD_WARN_THRESHOLD:
            msg = (
                f"dense cloud color is near-constant (max channel std "
                f"{color_std:.4g}) — appearance init carries almost no signal. "
                f"Check the Metashape export ('Save point colors')."
            )
            _log.warning("%s: %s", ply_path, msg)
            warnings.append(msg)

    if fixed_voxel_size is not None:
        voxel_size = float(fixed_voxel_size)
    else:
        voxel_size = robust_extent / voxel_size_factor

    if voxel_size <= 0.0:
        raise ValueError(f"voxel_size={voxel_size} (<=0)")

    out_xyz, out_rgb, final_voxel = _adaptive_voxel_downsample(
        xyz, rgb, voxel_size, target_max_points,
    )

    return InitCloud(
        xyz=out_xyz,
        rgb=out_rgb,
        scene_extent=scene_extent,
        n_loaded=n_loaded,
        voxel_size=final_voxel,
        aabb_min=aabb_min.astype(np.float32),
        aabb_max=aabb_max.astype(np.float32),
        robust_scene_extent=robust_extent,
        robust_aabb_min=robust_min.astype(np.float32),
        robust_aabb_max=robust_max.astype(np.float32),
        n_trimmed=n_trimmed,
        has_color=has_color,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _load_ply_xyz_rgb(ply_path: Path) -> tuple[np.ndarray, np.ndarray, bool]:
    """Load a PLY; return (xyz float32 [N,3], rgb float32 [N,3] in [0,1], has_color).

    Tolerates PLYs with:
    - no color (returns mid-gray 0.5, ``has_color=False``),
    - uint8 (red/green/blue 0..255), uint16 (0..65535) or float (0..1) colors,
    - lower-case (red/green/blue) or compact (r/g/b) color element names,
    - non-finite vertices (NaN/inf rows are dropped with a warning),
    - non-finite color entries (replaced with mid-gray).
    """
    ply_path = Path(ply_path)
    if not ply_path.is_file():
        raise FileNotFoundError(ply_path)
    data = PlyData.read(str(ply_path))
    if "vertex" not in [el.name for el in data.elements]:
        raise ValueError(f"{ply_path}: no 'vertex' element")
    v = data["vertex"]
    names = set(v.data.dtype.names or ())
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"{ply_path}: vertex element missing x/y/z (have {names})")

    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float32)

    color_keys: Optional[tuple[str, str, str]] = None
    for keys in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if set(keys).issubset(names):
            color_keys = keys
            break

    has_color = color_keys is not None
    if not has_color:
        rgb = np.full_like(xyz, 0.5, dtype=np.float32)
    else:
        r = np.asarray(v[color_keys[0]])
        g = np.asarray(v[color_keys[1]])
        b = np.asarray(v[color_keys[2]])
        rgb = np.stack([r, g, b], axis=1).astype(np.float32)
        # Non-finite color entries (rare, but poison the mean) -> mid-gray.
        rgb = np.where(np.isfinite(rgb), rgb, np.float32(0.5))
        # Detect integer colors: uint8 (0..255) or uint16 (0..65535) vs float (0..1).
        max_val = rgb.max(initial=0.0)
        if max_val > 255.5:
            rgb = rgb / 65535.0
        elif max_val > 1.5:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    # Drop non-finite vertices — a single NaN row would poison the AABB and
    # every voxel mean it lands in.
    finite = np.isfinite(xyz).all(axis=1)
    if not bool(finite.all()):
        n_bad = int((~finite).sum())
        _log.warning("%s: dropping %d non-finite vertices", ply_path, n_bad)
        xyz = xyz[finite]
        rgb = rgb[finite]

    return xyz, rgb, has_color


def _robust_aabb(xyz: np.ndarray, percentile: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis percentile AABB: [percentile, 100 - percentile] on each axis."""
    p = float(np.clip(percentile, 0.0, 50.0))
    lo = np.percentile(xyz, p, axis=0).astype(np.float64)
    hi = np.percentile(xyz, 100.0 - p, axis=0).astype(np.float64)
    return lo.astype(np.float32), hi.astype(np.float32)


def _adaptive_voxel_downsample(
    xyz: np.ndarray,
    rgb: np.ndarray,
    voxel_size: float,
    target_max_points: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Voxel-downsample targeting ``target_max_points``.

    Phase 1 (grow): while the count exceeds the target, multiply the voxel
    size by a density-predicted factor ``(count / target) ** 0.5`` (exact for
    surface-like clouds where count ~ voxel^-2; conservative for volumetric),
    clamped to [1.25, MAX_VOXEL_GROWTH_FACTOR]. Bounded iterations.

    Phase 2 (refine): once a fitting voxel size is found, geometric-bisect
    between the last too-small voxel (too many points) and the fitting one so
    the returned count reaches at least TARGET_FILL_RATIO * target. This
    avoids the old failure mode where a doubling step overshot and returned a
    small fraction of the budget.
    """
    out_xyz, out_rgb = _voxel_downsample_once(xyz, rgb, voxel_size)
    if out_xyz.shape[0] <= target_max_points:
        return out_xyz, out_rgb, voxel_size

    # Phase 1: grow until the count fits.
    lo = voxel_size          # produces too many points
    hi = voxel_size
    fitted: Optional[tuple[np.ndarray, np.ndarray, float]] = None
    count = out_xyz.shape[0]
    for _ in range(MAX_VOXEL_DOUBLE_ITERATIONS):
        factor = float(np.clip((count / target_max_points) ** 0.5,
                               1.25, MAX_VOXEL_GROWTH_FACTOR))
        hi = hi * factor
        out_xyz, out_rgb = _voxel_downsample_once(xyz, rgb, hi)
        count = out_xyz.shape[0]
        _log.debug("voxel %.4g -> %d points (target %d)", hi, count, target_max_points)
        if count <= target_max_points:
            fitted = (out_xyz, out_rgb, hi)
            break
        lo = hi

    if fitted is None:
        # The cloud refuses to compress (e.g. all points colinear at huge
        # density). Truncate randomly to target_max_points.
        rng = np.random.default_rng(0)
        pick = rng.choice(out_xyz.shape[0], size=target_max_points, replace=False)
        return out_xyz[pick], out_rgb[pick], hi

    # Phase 2: refine toward the budget.
    best = fitted
    min_fill = int(TARGET_FILL_RATIO * target_max_points)
    if best[0].shape[0] < min_fill:
        for _ in range(MAX_VOXEL_REFINE_ITERATIONS):
            mid = math.sqrt(lo * hi)  # geometric midpoint (count ~ voxel^-k)
            out_xyz, out_rgb = _voxel_downsample_once(xyz, rgb, mid)
            count = out_xyz.shape[0]
            _log.debug("refine voxel %.4g -> %d points", mid, count)
            if count <= target_max_points:
                hi = mid
                best = (out_xyz, out_rgb, mid)
                if count >= min_fill:
                    break
            else:
                lo = mid
    return best


def _voxel_downsample_once(
    xyz: np.ndarray,
    rgb: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One pass of voxel-grid downsample (mean per voxel)."""
    voxel_idx = np.floor(xyz / voxel_size).astype(np.int64)
    # np.unique on rows is O(N log N) but easy to read and fast enough for ~10M points.
    _, inv, counts = np.unique(voxel_idx, axis=0, return_inverse=True, return_counts=True)
    n_voxels = counts.shape[0]
    sum_xyz = np.zeros((n_voxels, 3), dtype=np.float64)
    sum_rgb = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(sum_xyz, inv, xyz)
    np.add.at(sum_rgb, inv, rgb)
    inv_count = (1.0 / counts).astype(np.float64)[:, None]
    out_xyz = (sum_xyz * inv_count).astype(np.float32)
    out_rgb = (sum_rgb * inv_count).astype(np.float32)
    return out_xyz, out_rgb
