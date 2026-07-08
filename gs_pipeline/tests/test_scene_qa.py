"""CPU unit tests for the post-training integrity gate."""
from __future__ import annotations

import numpy as np
import pytest

from gs_pipeline.trainer.scene_qa import validate_splats, QAResult


def _healthy(n=5000, seed=0):
    """A plausible, valid splat scene spread over a unit-ish volume."""
    rng = np.random.default_rng(seed)
    means = rng.normal(scale=1.0, size=(n, 3))
    scales = np.log(rng.uniform(0.01, 0.05, size=(n, 3)))   # small, sane splats
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = rng.normal(loc=2.0, scale=0.5, size=(n,))    # sigmoid(2)≈0.88 -> visible
    sh_dc = rng.normal(size=(n, 3))
    return means, scales, quats, opacities, sh_dc


def test_healthy_scene_passes_clean():
    res = validate_splats(*_healthy())
    assert isinstance(res, QAResult)
    assert res.passed
    assert not res.has_warnings()
    assert "passed all integrity checks" in res.verdict()
    assert res.stats["n_splats"] == 5000


def test_empty_scene_fails():
    res = validate_splats(
        np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 4)),
        np.zeros((0,)), np.zeros((0, 3)),
    )
    assert res.failed
    assert any(i.code == "empty" for i in res.issues)


def test_nan_means_fails():
    m, s, q, o, dc = _healthy()
    m[10] = np.nan
    res = validate_splats(m, s, q, o, dc)
    assert res.failed
    assert any(i.code == "non_finite" for i in res.issues)


def test_inf_scales_fails():
    m, s, q, o, dc = _healthy()
    s[5] = np.inf
    res = validate_splats(m, s, q, o, dc)
    assert res.failed
    assert any(i.code == "non_finite" for i in res.issues)


def test_collapsed_geometry_fails():
    n = 2000
    means = np.zeros((n, 3))  # all at the origin -> zero extent
    scales = np.log(np.full((n, 3), 0.02))
    quats = np.tile([1.0, 0, 0, 0], (n, 1))
    opacities = np.full((n,), 2.0)
    sh_dc = np.zeros((n, 3))
    res = validate_splats(means, scales, quats, opacities, sh_dc)
    assert res.failed
    assert any(i.code == "collapsed" for i in res.issues)


def test_all_transparent_fails():
    m, s, q, o, dc = _healthy()
    o[:] = -20.0  # sigmoid(-20) ~ 2e-9 -> effectively invisible
    res = validate_splats(m, s, q, o, dc)
    assert res.failed
    assert any(i.code == "blank" for i in res.issues)
    assert res.stats["visible_fraction"] == 0.0


def test_zero_quaternions_fails():
    m, s, q, o, dc = _healthy()
    q[:] = 0.0
    res = validate_splats(m, s, q, o, dc)
    assert res.failed
    assert any(i.code == "bad_quats" for i in res.issues)


def test_oversized_splats_warns_but_passes():
    n = 2000
    rng = np.random.default_rng(1)
    means = rng.normal(scale=1.0, size=(n, 3))          # extent ~ several units
    scales = np.log(np.full((n, 3), 50.0))              # each splat bigger than scene
    quats = np.tile([1.0, 0, 0, 0], (n, 1))
    opacities = np.full((n,), 3.0)
    sh_dc = np.zeros((n, 3))
    res = validate_splats(means, scales, quats, opacities, sh_dc)
    assert res.passed          # oversized is a warning, not a failure
    assert res.has_warnings()
    assert any(i.code == "oversized" for i in res.issues)


def test_few_splats_warns():
    res = validate_splats(*_healthy(n=200), min_splats=1000)
    assert res.passed
    assert any(i.code == "few_splats" for i in res.issues)


def test_verdict_and_dict_roundtrip():
    m, s, q, o, dc = _healthy()
    o[:] = -20.0
    res = validate_splats(m, s, q, o, dc)
    d = res.to_dict()
    assert d["passed"] is False
    assert d["verdict"].startswith("FAILED")
    assert any(iss["severity"] == "fail" for iss in d["issues"])
    assert "stats" in d


def test_nonfinite_short_circuits_before_stats():
    # A non-finite failure must not raise while computing later stats.
    m, s, q, o, dc = _healthy()
    o[0] = np.nan
    res = validate_splats(m, s, q, o, dc)
    assert res.failed
    # Extent/visibility stats are skipped after the non-finite bail-out.
    assert "scene_extent" not in res.stats
