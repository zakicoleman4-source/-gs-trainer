"""Post-training integrity gate for the exported Gaussian scene.

``quality_report.py`` *grades* a scene (PSNR, coverage, filtering).  This module
answers a different, blunter question: **is the exported splat actually a valid,
renderable scene, or did training silently produce garbage?**  A client saying
"it doesn't work" often means they received *a* file that renders to nothing —
all-transparent, collapsed to a point, or full of NaNs — with no explanation.

``validate_splats`` runs a handful of cheap, conservative checks over the final
Gaussian parameters and returns a verdict with plain-language issues.  It is
tuned to fire only on genuinely broken output (few false positives), so a
``fail`` is a real signal the job should be flagged rather than shipped as if
fine.  Pure numpy; fully unit tested; no torch.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

_log = logging.getLogger(__name__)

_C0 = 0.28209479177387814  # SH DC -> colour constant


@dataclass
class QAIssue:
    code: str
    severity: str  # "fail" | "warn"
    message: str


@dataclass
class QAResult:
    passed: bool                                  # False if any severity=="fail"
    issues: list[QAIssue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return not self.passed

    def has_warnings(self) -> bool:
        return any(i.severity == "warn" for i in self.issues)

    def verdict(self) -> str:
        if self.failed:
            fails = [i.message for i in self.issues if i.severity == "fail"]
            return "FAILED integrity check: " + "; ".join(fails)
        if self.has_warnings():
            warns = [i.message for i in self.issues if i.severity == "warn"]
            return "Passed with warnings: " + "; ".join(warns)
        return "Scene passed all integrity checks."

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "verdict": self.verdict(),
            "issues": [{"code": i.code, "severity": i.severity, "message": i.message}
                       for i in self.issues],
            "stats": self.stats,
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def validate_splats(
    means: np.ndarray,
    scales: np.ndarray,       # log-scale (pre-exp)
    quats: np.ndarray,        # (N, 4)
    opacities: np.ndarray,    # logit (pre-sigmoid)
    sh_dc: np.ndarray,        # (N, 3)
    *,
    min_splats: int = 1000,
    visible_opacity: float = 0.02,   # sigmoid(logit) above this = "contributes"
    min_visible_frac: float = 0.01,  # <1% visible -> effectively blank scene
) -> QAResult:
    """Validate the final Gaussian parameters. Returns a pass/warn/fail verdict.

    Fails only on genuinely broken output (empty, non-finite, collapsed to a
    point, blank/all-transparent, or degenerate rotations); warns on suspicious
    but potentially-usable output (very few splats, oversized splats).
    """
    issues: list[QAIssue] = []
    stats: dict = {}

    means = np.asarray(means, dtype=np.float64)
    n = int(means.shape[0]) if means.ndim == 2 else 0
    stats["n_splats"] = n

    # --- Empty ---------------------------------------------------------------
    if n == 0:
        issues.append(QAIssue("empty", "fail", "the scene contains zero splats"))
        return QAResult(passed=False, issues=issues, stats=stats)

    # --- Non-finite ----------------------------------------------------------
    arrays = {
        "means": means,
        "scales": np.asarray(scales, dtype=np.float64),
        "quats": np.asarray(quats, dtype=np.float64),
        "opacities": np.asarray(opacities, dtype=np.float64),
        "sh_dc": np.asarray(sh_dc, dtype=np.float64),
    }
    nonfinite = [name for name, a in arrays.items() if not np.all(np.isfinite(a))]
    if nonfinite:
        issues.append(QAIssue(
            "non_finite", "fail",
            f"NaN/Inf values in {', '.join(sorted(nonfinite))} (training diverged)",
        ))
        # Non-finite means/scales make the rest of the stats meaningless; bail.
        return QAResult(passed=False, issues=issues, stats=stats)

    scales = arrays["scales"]
    quats = arrays["quats"]
    opacities = arrays["opacities"]

    # --- Scene extent (collapsed geometry) -----------------------------------
    aabb_min = means.min(axis=0)
    aabb_max = means.max(axis=0)
    extent = float(np.linalg.norm(aabb_max - aabb_min))
    stats["scene_extent"] = round(extent, 6)
    if extent < 1e-6:
        issues.append(QAIssue(
            "collapsed", "fail",
            "all splats collapsed to a single point (zero scene extent)",
        ))

    # --- Visibility (blank / all-transparent) --------------------------------
    alpha = _sigmoid(opacities.reshape(-1))
    visible_frac = float(np.mean(alpha >= visible_opacity))
    stats["visible_fraction"] = round(visible_frac, 4)
    stats["mean_opacity"] = round(float(np.mean(alpha)), 4)
    if visible_frac < min_visible_frac:
        issues.append(QAIssue(
            "blank", "fail",
            f"only {visible_frac * 100:.2f}% of splats are visible "
            f"(opacity ≥ {visible_opacity}); the scene renders to nearly nothing",
        ))

    # --- Rotations (degenerate quaternions) ----------------------------------
    qnorm = np.linalg.norm(quats, axis=1)
    zero_q_frac = float(np.mean(qnorm < 1e-8))
    stats["zero_quat_fraction"] = round(zero_q_frac, 4)
    if zero_q_frac > 0.5:
        issues.append(QAIssue(
            "bad_quats", "fail",
            f"{zero_q_frac * 100:.0f}% of rotations are zero-length "
            "(splats cannot be oriented)",
        ))

    # --- Scale sanity (warn only) --------------------------------------------
    exp_scales = np.exp(np.clip(scales, -30.0, 30.0))
    max_axis = exp_scales.max(axis=1)
    median_scale = float(np.median(max_axis))
    stats["median_splat_size"] = round(median_scale, 6)
    if extent > 0 and median_scale > extent:
        issues.append(QAIssue(
            "oversized", "warn",
            "median splat is larger than the whole scene "
            "(likely under-converged or too few iterations)",
        ))
    if median_scale < 1e-6 and extent > 1e-6:
        issues.append(QAIssue(
            "degenerate_scale", "warn",
            "median splat size is ~0 (splats may be invisibly small)",
        ))

    # --- Too few splats (warn only) ------------------------------------------
    if n < min_splats:
        issues.append(QAIssue(
            "few_splats", "warn",
            f"only {n:,} splats — unusually sparse for a finished scene",
        ))

    passed = not any(i.severity == "fail" for i in issues)
    return QAResult(passed=passed, issues=issues, stats=stats)
