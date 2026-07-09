"""Post-training Gaussian splat filtering.

Removes low-quality splats from a trained scene to reduce file size and
improve rendering quality. Three independent filters are chained:

1. **Opacity** — removes near-transparent splats (sigmoid(logit) < threshold).
2. **Scale** — removes splats with extreme axis scales (likely floaters/blobs).
   When ``scene_extent`` is known, splats larger than the whole scene are
   always removed (they are unambiguous junk).
3. **Statistical Outlier Removal (SOR)** — removes spatially isolated splats
   using a k-NN distance test.

The SOR stage is *adaptive* by default (``adaptive=True``): instead of the
classic ``global_mean + std_ratio * global_std`` cutoff — whose mean/std are
inflated by the very floaters it is meant to catch ("masking"), so heavily
contaminated scenes keep their floaters while clean scenes lose good edge
splats — it uses a robust two-step scheme:

a. **Gross-outlier screen** — splats whose mean k-NN distance exceeds
   ``median + 8 * (1.4826 * MAD)`` *and-or* ``3 * median`` (whichever is
   larger) are unambiguous floaters and are always removed (uncapped).
b. **Decontaminated statistical cutoff** — mean/std are re-estimated on the
   remaining (clean) splats and the configured ``std_ratio`` rule is applied
   to *those* statistics. This keeps the meaning of ``sor_std_ratio`` intact
   while fixing the masking problem.

Two safety guards protect real geometry:

- **Relative floor** — no splat with mean k-NN distance below
  ``1.7 * median`` is ever removed by the statistical cutoff. On dense,
  well-behaved clouds (uniform surfaces) this makes the adaptive SOR
  *strictly safer* than the classic formula, which happily eats corner/edge
  splats of a perfectly clean cloud.
- **Removal cap** — the statistical cutoff may remove at most
  ``max_remove_frac`` (default 10%) of the cloud; if it would remove more,
  only the worst offenders (largest distances) up to the cap are removed and
  a warning is recorded in the report.

Set ``adaptive=False`` to reproduce the legacy classic-SOR behavior exactly.

All functions operate on numpy arrays in optimizer space (opacities are
logits, scales are log-scale) matching the INRIA PLY layout from
``export_ply.py``. k-NN uses ``scipy.spatial.KDTree`` when available
(O(N log N)); without scipy a brute-force blockwise fallback handles clouds
up to ``_BRUTE_FORCE_MAX_N`` points, beyond which SOR is skipped with a
warning rather than crashing the pipeline.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Tuple

import numpy as np

_log = logging.getLogger(__name__)

# Type alias for the full set of per-splat arrays.
_Arrays = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# --- Tunable safety constants (adaptive SOR) --------------------------------
# Gross-outlier screen: remove if mean_knn_dist > max(median + MULT*sigma_mad,
# REL*median). Both terms must be generous — this set is exempt from the cap.
_SOR_GROSS_MULT = 8.0
_SOR_GROSS_REL = 3.0
# Statistical cutoff never removes splats below FLOOR_REL * median distance.
_SOR_FLOOR_REL = 1.7
# Brute-force k-NN fallback (no scipy) is only attempted up to this size.
_BRUTE_FORCE_MAX_N = 50_000
# Warn (never relax) when a semantic stage removes more than this fraction:
# a huge removal there signals a training pathology worth surfacing.
_OPACITY_WARN_FRAC = 0.50
_SCALE_WARN_FRAC = 0.30
_TOTAL_WARN_FRAC = 0.60
# A splat whose largest axis exceeds the whole scene extent is junk.
_SCALE_EXTENT_MULT = 1.0


def _apply_mask(
    mask: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
) -> _Arrays:
    """Index all splat arrays by a boolean mask, returning the filtered subset."""
    return (
        means[mask],
        scales[mask],
        quats[mask],
        opacities[mask],
        sh_dc[mask],
        sh_rest[mask],
    )


# ---------------------------------------------------------------------------
# k-NN backends
# ---------------------------------------------------------------------------

def _load_kdtree():
    """Return scipy's KDTree class, or None when scipy is unavailable.

    Isolated in a helper so tests can monkeypatch the no-scipy path.
    """
    try:
        from scipy.spatial import KDTree
        return KDTree
    except ImportError:  # pragma: no cover - exercised via monkeypatch
        return None


def _knn_mean_dists_brute(means: np.ndarray, k_eff: int, block: int = 2048) -> np.ndarray:
    """Blockwise brute-force mean distance to the k_eff nearest neighbors.

    O(N^2) memory-bounded fallback for when scipy is absent.
    """
    n = means.shape[0]
    pts = means.astype(np.float64)
    sq = np.sum(pts * pts, axis=1)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, block):
        e = min(s + block, n)
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * (pts[s:e] @ pts.T)
        np.maximum(d2, 0.0, out=d2)
        # k_eff+1 smallest includes the (near-)zero self distance.
        part = np.partition(d2, k_eff, axis=1)[:, : k_eff + 1]
        d = np.sqrt(part)
        # Drop the self distance (the smallest entry) from the mean.
        out[s:e] = (d.sum(axis=1) - d.min(axis=1)) / k_eff
    return out


def _knn_mean_dists(means: np.ndarray, k_eff: int) -> np.ndarray | None:
    """Mean distance to each point's k_eff nearest neighbors.

    scipy KDTree fast path; brute-force fallback without scipy. Returns None
    if no backend can handle the cloud (scipy absent and N too large).
    """
    kdtree_cls = _load_kdtree()
    if kdtree_cls is not None:
        tree = kdtree_cls(means)
        # k_eff+1 because the closest neighbor is the point itself (distance 0).
        dists, _ = tree.query(means, k=k_eff + 1)
        if dists.ndim == 1:
            dists = dists[:, None]
        return np.mean(dists[:, 1:], axis=1)
    if means.shape[0] <= _BRUTE_FORCE_MAX_N:
        return _knn_mean_dists_brute(means, k_eff)
    return None


# ---------------------------------------------------------------------------
# Stage mask builders (mask=True means KEEP)
# ---------------------------------------------------------------------------

def _opacity_mask(opacities: np.ndarray, min_opacity: float) -> tuple[np.ndarray, dict[str, Any]]:
    actual = 1.0 / (1.0 + np.exp(-opacities))
    keep = actual >= min_opacity
    stats: dict[str, Any] = {"threshold": float(min_opacity)}
    return keep, stats


def _scale_mask(
    scales: np.ndarray,
    max_scale_factor: float,
    scene_extent: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    actual = np.exp(scales)  # (N, 3)
    median_scale = float(np.median(actual))
    max_scale = median_scale * max_scale_factor
    if scene_extent is not None and scene_extent > 0:
        # A splat as large as the entire scene is unambiguous junk, even when
        # the median-based threshold is too lenient to catch it.
        max_scale = min(max_scale, _SCALE_EXTENT_MULT * float(scene_extent))
    keep = np.all(actual <= max_scale, axis=1)
    stats: dict[str, Any] = {
        "median_scale": median_scale,
        "threshold": float(max_scale),
        "scene_extent_capped": bool(
            scene_extent is not None
            and scene_extent > 0
            and _SCALE_EXTENT_MULT * scene_extent < median_scale * max_scale_factor
        ),
    }
    return keep, stats


def _sor_mask(
    means: np.ndarray,
    k: int,
    std_ratio: float,
    adaptive: bool,
    max_remove_frac: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = means.shape[0]
    stats: dict[str, Any] = {"adaptive": bool(adaptive), "skipped": False, "capped": False}
    keep_all = np.ones(n, dtype=bool)

    k_eff = min(k, n - 1)
    if adaptive:
        # Keep the neighborhood local on tiny clouds: a k comparable to N
        # averages over the whole cloud and washes out the outlier signal.
        k_eff = min(k_eff, max(4, n // 3))
    stats["k_eff"] = int(max(k_eff, 0))
    if k_eff <= 0:
        # Only 1 splat — nothing to compare against.
        stats["skipped"] = True
        return keep_all, stats

    mean_dists = _knn_mean_dists(means, k_eff)
    if mean_dists is None:
        stats["skipped"] = True
        stats["skip_reason"] = (
            f"scipy unavailable and N={n} exceeds brute-force limit "
            f"{_BRUTE_FORCE_MAX_N}"
        )
        return keep_all, stats

    if not adaptive:
        # Legacy classic SOR: cutoff from (contaminated) global mean/std.
        threshold = float(np.mean(mean_dists) + std_ratio * np.std(mean_dists))
        stats["threshold"] = threshold
        return mean_dists <= threshold, stats

    med = float(np.median(mean_dists))
    sigma_mad = float(1.4826 * np.median(np.abs(mean_dists - med)))
    if sigma_mad <= 0.0:
        # Degenerate (e.g. many identical distances) — fall back to std.
        sigma_mad = float(np.std(mean_dists))
    # (a) Gross-outlier screen: unambiguous floaters, exempt from the cap.
    gross_thr = max(med + _SOR_GROSS_MULT * sigma_mad, _SOR_GROSS_REL * med)
    gross = mean_dists > gross_thr
    # (b) Decontaminated statistical cutoff on the remaining splats.
    clean = mean_dists[~gross]
    if clean.size == 0:
        stats["threshold_gross"] = float(gross_thr)
        stats["n_gross"] = int(gross.sum())
        stats["n_statistical"] = 0
        return ~gross, stats
    stat_thr = float(np.mean(clean) + std_ratio * np.std(clean))
    # Relative floor: never statistically remove splats near the median.
    stat_thr = max(stat_thr, _SOR_FLOOR_REL * med)
    stat = (~gross) & (mean_dists > stat_thr)
    # Removal cap: bound the statistical removals to protect real geometry.
    max_stat = int(np.floor(n * max_remove_frac))
    if int(stat.sum()) > max_stat:
        stats["capped"] = True
        idx = np.where(stat)[0]
        worst = idx[np.argsort(mean_dists[idx])[::-1][:max_stat]]
        stat = np.zeros(n, dtype=bool)
        stat[worst] = True
    stats["threshold_gross"] = float(gross_thr)
    stats["threshold_statistical"] = float(stat_thr)
    stats["n_gross"] = int(gross.sum())
    stats["n_statistical"] = int(stat.sum())
    return ~(gross | stat), stats


# ---------------------------------------------------------------------------
# Individual filters (public API — signatures preserved)
# ---------------------------------------------------------------------------

def filter_opacity(
    means: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
    *,
    min_opacity: float = 0.01,
) -> _Arrays:
    """Remove splats with ``sigmoid(opacity_logit) < min_opacity``.

    Opacities in the PLY are stored as logits (pre-sigmoid).
    """
    if opacities.shape[0] == 0:
        return means, scales, quats, opacities, sh_dc, sh_rest
    mask, _ = _opacity_mask(opacities, min_opacity)
    return _apply_mask(mask, means, scales, quats, opacities, sh_dc, sh_rest)


def filter_scale(
    means: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
    *,
    max_scale_factor: float = 10.0,
    scene_extent: float | None = None,
) -> _Arrays:
    """Remove splats with extreme scales.

    ``max_scale = median(scale) * max_scale_factor``.
    A splat is removed if *any* of its three axes exceeds ``max_scale``
    (after applying ``exp()`` to convert from log-space).
    When ``scene_extent`` is provided, the threshold is additionally capped
    at the scene extent — a splat larger than the whole scene is junk.
    """
    if scales.shape[0] == 0:
        return means, scales, quats, opacities, sh_dc, sh_rest
    mask, _ = _scale_mask(scales, max_scale_factor, scene_extent)
    return _apply_mask(mask, means, scales, quats, opacities, sh_dc, sh_rest)


def filter_statistical_outlier(
    means: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
    *,
    k: int = 20,
    std_ratio: float = 2.0,
    adaptive: bool = True,
    max_remove_frac: float = 0.10,
) -> _Arrays:
    """Remove spatially isolated splats using Statistical Outlier Removal (SOR).

    For each splat, compute the mean distance to its ``k`` nearest neighbors.
    With ``adaptive=True`` (default) a robust two-step cutoff is used (gross
    MAD-based screen + decontaminated mean/std rule, with a relative floor and
    a ``max_remove_frac`` cap on statistical removals — see module docstring).
    With ``adaptive=False`` the legacy classic cutoff
    ``mean_dist > global_mean + std_ratio * global_std`` is reproduced exactly.
    """
    n = means.shape[0]
    if n == 0:
        return means, scales, quats, opacities, sh_dc, sh_rest
    mask, _ = _sor_mask(means, k, std_ratio, adaptive, max_remove_frac)
    return _apply_mask(mask, means, scales, quats, opacities, sh_dc, sh_rest)


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------

@dataclass
class FilterReport:
    """Summary of how many splats each filter stage removed.

    ``stages`` holds one dict per stage with json-native values
    (name, n_before, n_after, n_removed, pct_removed + stage-specific
    thresholds/flags) for report.json. ``warnings`` lists over-pruning or
    skipped-stage notices.
    """
    n_input: int
    n_after_opacity: int
    n_after_scale: int
    n_after_sor: int
    n_output: int
    stages: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def summary(self) -> str:
        def _pct(removed: int, before: int) -> str:
            return f"{100.0 * removed / max(before, 1):.1f}%"

        lines = [
            f"Filter: {self.n_input} -> {self.n_output} splats "
            f"({self.n_input - self.n_output} removed, "
            f"{100 * (1 - self.n_output / max(self.n_input, 1)):.1f}%)",
            f"  opacity: -{self.n_input - self.n_after_opacity}"
            f" ({_pct(self.n_input - self.n_after_opacity, self.n_input)})",
            f"  scale:   -{self.n_after_opacity - self.n_after_scale}"
            f" ({_pct(self.n_after_opacity - self.n_after_scale, self.n_after_opacity)})",
            f"  SOR:     -{self.n_after_scale - self.n_after_sor}"
            f" ({_pct(self.n_after_scale - self.n_after_sor, self.n_after_scale)})",
        ]
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dict for report.json."""
        return {
            "n_input": self.n_input,
            "n_after_opacity": self.n_after_opacity,
            "n_after_scale": self.n_after_scale,
            "n_after_sor": self.n_after_sor,
            "n_output": self.n_output,
            "stages": self.stages,
            "warnings": self.warnings,
            "summary": self.summary,
        }


def _stage_entry(name: str, n_before: int, n_after: int, extra: dict[str, Any]) -> dict[str, Any]:
    removed = n_before - n_after
    entry: dict[str, Any] = {
        "name": name,
        "n_before": int(n_before),
        "n_after": int(n_after),
        "n_removed": int(removed),
        "pct_removed": round(100.0 * removed / max(n_before, 1), 2),
    }
    entry.update(extra)
    return entry


# ---------------------------------------------------------------------------
# Chained filter
# ---------------------------------------------------------------------------

def filter_scene(
    *,
    means: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
    scene_extent: float | None = None,
    min_opacity: float = 0.005,
    sor_k: int = 20,
    sor_std_ratio: float = 2.0,
    max_scale_factor: float = 10.0,
    adaptive: bool = True,
    sor_max_remove_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, FilterReport]:
    """Chain all filters: opacity -> scale -> SOR.

    Returns the six filtered arrays plus a :class:`FilterReport` carrying
    per-stage stats and over-pruning warnings for report.json.
    ``adaptive=False`` reproduces the legacy fixed-threshold behavior.
    """
    n_input = means.shape[0]
    stages: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Opacity filter. Threshold is semantic (invisible splats) and never
    #    relaxed — but a huge removal signals a training pathology, so warn.
    if n_input > 0:
        op_mask, op_stats = _opacity_mask(opacities, min_opacity)
        means, scales, quats, opacities, sh_dc, sh_rest = _apply_mask(
            op_mask, means, scales, quats, opacities, sh_dc, sh_rest,
        )
    else:
        op_stats = {"threshold": float(min_opacity)}
    n_after_opacity = means.shape[0]
    stages.append(_stage_entry("opacity", n_input, n_after_opacity, op_stats))
    if n_input > 0 and (n_input - n_after_opacity) / n_input > _OPACITY_WARN_FRAC:
        warnings.append(
            f"opacity filter removed "
            f"{100.0 * (n_input - n_after_opacity) / n_input:.1f}% of splats "
            f"(> {100 * _OPACITY_WARN_FRAC:.0f}%) — possible training pathology"
        )

    # 2. Scale filter (median-relative threshold, capped at scene extent).
    if n_after_opacity > 0:
        sc_mask, sc_stats = _scale_mask(scales, max_scale_factor, scene_extent)
        means, scales, quats, opacities, sh_dc, sh_rest = _apply_mask(
            sc_mask, means, scales, quats, opacities, sh_dc, sh_rest,
        )
    else:
        sc_stats = {}
    n_after_scale = means.shape[0]
    stages.append(_stage_entry("scale", n_after_opacity, n_after_scale, sc_stats))
    if (
        n_after_opacity > 0
        and (n_after_opacity - n_after_scale) / n_after_opacity > _SCALE_WARN_FRAC
    ):
        warnings.append(
            f"scale filter removed "
            f"{100.0 * (n_after_opacity - n_after_scale) / n_after_opacity:.1f}% "
            f"of splats (> {100 * _SCALE_WARN_FRAC:.0f}%) — check max_scale_factor"
        )

    # 3. Statistical Outlier Removal (adaptive robust cutoff by default).
    if n_after_scale > 0:
        sor_keep, sor_stats = _sor_mask(
            means, sor_k, sor_std_ratio, adaptive, sor_max_remove_frac,
        )
        means, scales, quats, opacities, sh_dc, sh_rest = _apply_mask(
            sor_keep, means, scales, quats, opacities, sh_dc, sh_rest,
        )
    else:
        sor_stats = {"skipped": True}
    n_after_sor = means.shape[0]
    stages.append(_stage_entry("sor", n_after_scale, n_after_sor, sor_stats))
    if sor_stats.get("skipped") and sor_stats.get("skip_reason"):
        warnings.append(f"SOR skipped: {sor_stats['skip_reason']}")
    if sor_stats.get("capped"):
        warnings.append(
            f"SOR statistical removal capped at "
            f"{100 * sor_max_remove_frac:.0f}% of the cloud — only the worst "
            f"offenders were removed"
        )

    if n_input > 0 and (n_input - n_after_sor) / n_input > _TOTAL_WARN_FRAC:
        warnings.append(
            f"filter chain removed "
            f"{100.0 * (n_input - n_after_sor) / n_input:.1f}% of all splats "
            f"(> {100 * _TOTAL_WARN_FRAC:.0f}%) — output may be over-pruned"
        )

    report = FilterReport(
        n_input=n_input,
        n_after_opacity=n_after_opacity,
        n_after_scale=n_after_scale,
        n_after_sor=n_after_sor,
        n_output=n_after_sor,
        stages=stages,
        warnings=warnings,
    )
    _log.info("Post-training filter:\n%s", report.summary)
    for w in warnings:
        _log.warning("Filter: %s", w)

    return means, scales, quats, opacities, sh_dc, sh_rest, report
