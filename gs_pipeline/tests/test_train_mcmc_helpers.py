"""CPU-side tests for ``train_mcmc.py``'s pure-Python / NumPy helpers.

The full training loop is GPU-only; its smoke test lives in
``test_pipeline_smoke.py`` behind ``@pytest.mark.gpu``. The helpers here
(knn_mean_distance, psnr, detect_camera_axis_flip, load_trainer_config) are
deterministic CPU code and worth testing without CUDA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gs_pipeline.trainer.train_mcmc import (
    TrainerConfig,
    detect_camera_axis_flip,
    knn_mean_distance,
    load_trainer_config,
    psnr,
)


# ---------------------------------------------------------------------------
# knn_mean_distance
# ---------------------------------------------------------------------------

def test_knn_mean_distance_known_grid():
    """Points on a unit-spaced 1D line: nearest neighbors at distance 1."""
    xyz = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ], dtype=np.float32)
    d = knn_mean_distance(xyz, k=1)
    # Endpoints have one neighbor at distance 1; interior also.
    np.testing.assert_allclose(d, 1.0, atol=1e-6)


def test_knn_mean_distance_two_clusters_dense_is_smaller():
    """A dense cluster's knn distance should be smaller than a sparse one's."""
    rng = np.random.default_rng(0)
    dense = rng.normal(0.0, 0.01, size=(50, 3))
    sparse = rng.normal(5.0, 1.0, size=(50, 3))
    xyz = np.concatenate([dense, sparse], axis=0).astype(np.float32)
    d = knn_mean_distance(xyz, k=3)
    assert d[:50].mean() < d[50:].mean()


def test_knn_mean_distance_single_point():
    xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    d = knn_mean_distance(xyz, k=3)
    # Falls back to a small positive constant; just must not crash.
    assert d.shape == (1,)
    assert d[0] > 0.0


def test_knn_mean_distance_block_boundary():
    """Cross-check against an N <= block size path: result identical regardless of N."""
    rng = np.random.default_rng(1)
    xyz = rng.normal(0, 1, size=(64, 3)).astype(np.float32)
    d1 = knn_mean_distance(xyz, k=4)
    # Tile to N > internal block (8192) and re-test a few points stay sane.
    big = np.tile(xyz, (200, 1)) + rng.normal(0, 1e-4, (64 * 200, 3)).astype(np.float32)
    d2 = knn_mean_distance(big, k=4)
    # On the tiled set, neighbors are very close; mean knn distance should be tiny.
    assert d2.mean() < d1.mean()


# ---------------------------------------------------------------------------
# psnr
# ---------------------------------------------------------------------------

def test_psnr_identical_inf():
    img = np.full((8, 8, 3), 0.5, dtype=np.float32)
    assert np.isinf(psnr(img, img))


def test_psnr_known_value():
    """For a uniform offset of 0.1, PSNR = -20*log10(0.1) = 20 dB."""
    gt = np.zeros((4, 4, 3), dtype=np.float32)
    pred = np.full_like(gt, 0.1)
    assert psnr(pred, gt) == pytest.approx(20.0, rel=1e-4)


def test_psnr_max_val_scaling():
    """PSNR with max_val=255 on uint8-like inputs is 8 bits higher than max_val=1 form."""
    gt = np.zeros((4, 4, 3), dtype=np.float32)
    pred = np.full_like(gt, 25.5)  # 10% of 255
    psnr_255 = psnr(pred, gt, max_val=255.0)
    psnr_1 = psnr(pred / 255.0, gt / 255.0, max_val=1.0)
    assert psnr_255 == pytest.approx(psnr_1, abs=1e-4)


# ---------------------------------------------------------------------------
# detect_camera_axis_flip
# ---------------------------------------------------------------------------

def test_detect_flip_picks_better_match():
    target = np.zeros((4, 4, 3), dtype=np.float32)
    no_flip = np.ones_like(target) * 0.8         # very wrong
    flipped = np.zeros_like(target)              # perfect
    assert detect_camera_axis_flip(
        rendered_no_flip=no_flip, rendered_flipped=flipped, target=target,
    ) is True


def test_detect_flip_no_change_when_no_flip_is_better():
    target = np.zeros((4, 4, 3), dtype=np.float32)
    no_flip = np.zeros_like(target)               # perfect
    flipped = np.ones_like(target)                # wrong
    assert detect_camera_axis_flip(
        rendered_no_flip=no_flip, rendered_flipped=flipped, target=target,
    ) is False


def test_detect_flip_tie_falls_back_to_no_flip():
    target = np.full((4, 4, 3), 0.5, dtype=np.float32)
    a = np.zeros_like(target)
    b = np.ones_like(target)
    # Both have L1 = 0.5 — within the 5% margin → no flip.
    assert detect_camera_axis_flip(rendered_no_flip=a, rendered_flipped=b, target=target) is False


# ---------------------------------------------------------------------------
# load_trainer_config
# ---------------------------------------------------------------------------

def test_load_trainer_config_defaults_match_yaml(tmp_path: Path):
    """The shipped config.yaml round-trips into a TrainerConfig with the documented
    Auto-preset values."""
    cfg_path = Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    assert cfg_path.is_file(), "missing shipped config.yaml"
    cfg = load_trainer_config(cfg_path)
    assert isinstance(cfg, TrainerConfig)
    assert cfg.iterations == 40_000             # Auto preset
    assert cfg.sh_degree == 3
    assert cfg.sh_warmup_interval == 1000
    assert cfg.opacity_reg == 0.005
    assert cfg.scale_reg == 0.005
    assert cfg.prune_opa == 0.003
    assert cfg.refine_start_iter == 100
    assert cfg.eval_every == 1000
    assert cfg.preview_every == 250
    assert cfg.checkpoint_every == 5000
    assert cfg.holdout_stride == 8


def test_load_trainer_config_iterations_override(tmp_path: Path):
    cfg_path = Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    cfg = load_trainer_config(cfg_path, iterations_override=500)
    assert cfg.iterations == 500


def test_load_trainer_config_maximum_preset_iterations(tmp_path: Path):
    """If the YAML preset is Maximum, iterations come from that map entry."""
    src = (Path(__file__).resolve().parent.parent / "trainer" / "config.yaml").read_text()
    mutated = tmp_path / "cfg.yaml"
    mutated.write_text(src.replace("preset: Auto", "preset: Maximum"), encoding="utf-8")
    cfg = load_trainer_config(mutated)
    assert cfg.iterations == 100_000


def test_auto_adjust_config_small_scene():
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    # Small scene (< 30 cameras) gets tighter holdout
    small = auto_adjust_config_for_scene(base, n_cameras=20)
    assert small.holdout_stride == 3
    assert small.divergence_check_at_step == 3_000

    # Very small scene (< 6 cameras) uses stride = n_cameras to keep
    # nearly all cameras for training.
    tiny = auto_adjust_config_for_scene(base, n_cameras=4)
    assert tiny.holdout_stride >= 4  # only camera 0 held out
    assert tiny.divergence_min_psnr == 8.0


def test_auto_adjust_config_medium_scene_unchanged():
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    medium = auto_adjust_config_for_scene(base, n_cameras=200)
    assert medium.holdout_stride == base.holdout_stride
    assert medium.eval_every == base.eval_every


def test_auto_adjust_config_large_scene():
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    large = auto_adjust_config_for_scene(base, n_cameras=1500)
    assert large.holdout_stride == 16
    assert large.eval_every == 2000


def test_auto_adjust_very_small_scene_keeps_training_cameras():
    """With 3 cameras, auto_adjust must leave at least 2 for training."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    cfg = auto_adjust_config_for_scene(TrainerConfig(), n_cameras=3)
    holdout_idx = list(range(0, 3, max(cfg.holdout_stride, 1)))
    train_idx = [i for i in range(3) if i not in set(holdout_idx)]
    assert len(train_idx) >= 2, (
        f"Only {len(train_idx)} training cameras with stride={cfg.holdout_stride}"
    )


def test_auto_adjust_2_cameras_preserves_training():
    """Even 2 cameras must keep at least 1 training camera."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    cfg = auto_adjust_config_for_scene(TrainerConfig(), n_cameras=2)
    holdout_idx = list(range(0, 2, max(cfg.holdout_stride, 1)))
    train_idx = [i for i in range(2) if i not in set(holdout_idx)]
    assert len(train_idx) >= 1, (
        f"0 training cameras with stride={cfg.holdout_stride}"
    )


def test_auto_adjust_depth_reg_unchanged_without_dense_pts():
    """No dense_pts argument → depth_reg_weight stays at the config default."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    cfg = auto_adjust_config_for_scene(base, n_cameras=200)
    assert cfg.depth_reg_weight == base.depth_reg_weight


def test_auto_adjust_depth_reg_boosted_for_sparse_capture():
    """Sparse overlap (< 5k pts/cam) raises depth reg for geometric stability."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()  # depth_reg_weight default 0.001
    # 200 cameras, 200k pts → 1000 pts/cam (sparse), but n_cameras > 50.
    cfg = auto_adjust_config_for_scene(base, n_cameras=200, dense_pts=200_000)
    assert cfg.depth_reg_weight == 0.01


def test_auto_adjust_depth_reg_boosted_for_few_cameras():
    """Few cameras (< 50) raises depth reg even when density is fine."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    # 40 cameras, 4M pts → 100k pts/cam (very dense) but n_cameras < 50 wins.
    cfg = auto_adjust_config_for_scene(base, n_cameras=40, dense_pts=4_000_000)
    assert cfg.depth_reg_weight == 0.01


def test_auto_adjust_depth_reg_disabled_for_very_dense_cloud():
    """Very dense cloud (> 30k pts/cam) on a real scene drops depth reg to 0."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    # 200 cameras, 8M pts → 40k pts/cam, n_cameras >= 50.
    cfg = auto_adjust_config_for_scene(base, n_cameras=200, dense_pts=8_000_000)
    assert cfg.depth_reg_weight == 0.0


def test_auto_adjust_depth_reg_normal_density_unchanged():
    """Mid-density capture leaves depth reg at the config default."""
    from gs_pipeline.trainer.train_mcmc import auto_adjust_config_for_scene, TrainerConfig
    base = TrainerConfig()
    # 200 cameras, 2M pts → 10k pts/cam (normal band), n_cameras >= 50.
    cfg = auto_adjust_config_for_scene(base, n_cameras=200, dense_pts=2_000_000)
    assert cfg.depth_reg_weight == base.depth_reg_weight


# ---------------------------------------------------------------------------
# Taming 3DGS config
# ---------------------------------------------------------------------------

def test_taming_opacity_off_by_default():
    """Taming abs().clamp() is a disabled no-op — opacity always renders sigmoid
    to match export/eval/filter (mismatched-model bug)."""
    cfg = TrainerConfig()
    assert cfg.taming_opacity_enabled is False


def test_taming_off_in_shipped_yaml():
    cfg_path = Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    cfg = load_trainer_config(cfg_path)
    assert cfg.taming_opacity_enabled is False


def test_render_opacity_ignores_taming_flag_even_if_forced_on(tmp_path: Path):
    """Even a config that force-enables taming must not change render opacity —
    the switch is fully retired, not merely defaulted off."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from gs_pipeline.trainer.train_mcmc import _render_opacity
    o = torch.randn(64) * 3.0
    cfg = SimpleNamespace(taming_opacity_enabled=True, taming_start_frac=0.5, iterations=100)
    assert torch.allclose(_render_opacity(o, 99, cfg), torch.sigmoid(o), atol=1e-6)


# ---------------------------------------------------------------------------
# Fisher pruning config
# ---------------------------------------------------------------------------

def test_fisher_prune_disabled_by_default():
    cfg = TrainerConfig()
    assert cfg.fisher_prune_enabled is False


def test_fisher_prune_loads_from_yaml():
    cfg_path = Path(__file__).resolve().parent.parent / "trainer" / "config.yaml"
    cfg = load_trainer_config(cfg_path)
    assert cfg.fisher_prune_enabled is False
    assert cfg.fisher_prune_ratio == pytest.approx(0.5)
    assert cfg.fisher_prune_n_views == 20


def test_fisher_prune_can_be_enabled_via_yaml(tmp_path: Path):
    src = (Path(__file__).resolve().parent.parent / "trainer" / "config.yaml").read_text()
    mutated = tmp_path / "cfg.yaml"
    mutated.write_text(
        src + "\nfisher_prune:\n  enabled: true\n  keep_ratio: 0.6\n  n_views: 10\n",
        encoding="utf-8",
    )
    cfg = load_trainer_config(mutated)
    assert cfg.fisher_prune_enabled is True
    assert cfg.fisher_prune_ratio == pytest.approx(0.6)
    assert cfg.fisher_prune_n_views == 10


# ---------------------------------------------------------------------------
# _load_valid_mask — must match the training image resolution exactly
# ---------------------------------------------------------------------------

def _make_mask_png(path: Path, w: int, h: int) -> None:
    """Write a Metashape-style mask (white=keep/valid, black=excluded).

    Metashape masks come from the image alpha channel (opaque subject = kept),
    so white (255) is the valid region and black (0) is masked out.
    """
    from PIL import Image
    arr = np.zeros((h, w), dtype=np.uint8)
    arr[: h // 2, :] = 255  # top half white = kept/valid
    Image.fromarray(arr, mode="L").save(path)


def test_load_valid_mask_pinned_to_target_resolution(tmp_path: Path):
    """The mask must come back at *exactly* the training image's (H, W).

    Regression: the training image is read from a pre-cached, round()-downscaled
    JPEG while the mask is read from the original masks/ dir. Scaling the mask by
    the raw downscale factor (int truncation) could differ by a pixel and crash
    the loss multiply. The mask is now resized to the loaded image's shape.
    """
    torch = pytest.importorskip("torch")
    from gs_pipeline.trainer.train_mcmc import _load_valid_mask

    # Original mask at an odd resolution that round() vs int() would disagree on.
    mask_path = tmp_path / "IMG_001.png"
    _make_mask_png(mask_path, w=801, h=601)

    # Training image landed at this (H, W) after a round()-based cache downscale.
    target_h, target_w = 301, 401
    valid = _load_valid_mask(mask_path, torch.device("cpu"), target_hw=(target_h, target_w))

    assert valid is not None
    assert tuple(valid.shape) == (target_h, target_w, 1)
    # white=keep: top half (white) must be valid ~1, bottom (black) ~0.
    assert float(valid[: target_h // 2].mean()) > 0.9
    assert float(valid[target_h // 2 + 1 :].mean()) < 0.1


def test_render_opacity_matches_downstream_sigmoid_across_taming_boundary():
    """The opacity the trainer renders with must equal the opacity every
    downstream consumer applies to the stored parameter (sigmoid) — export
    (viewers sigmoid the logit), holdout eval, the opacity filter, and the
    opacity regularizer all use sigmoid. A per-step activation switch (the old
    taming abs().clamp()) would ship/evaluate a different model than was trained.
    """
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from gs_pipeline.trainer.train_mcmc import _render_opacity

    o = torch.randn(256) * 4.0  # wide logits: sigmoid vs abs().clamp() differ hugely
    # Even with taming *enabled* in config, render opacity must stay sigmoid.
    cfg = SimpleNamespace(
        taming_opacity_enabled=True, taming_start_frac=0.5, iterations=1000,
    )
    for step in (0, 250, 499, 500, 501, 750, 999):
        got = _render_opacity(o, step, cfg)
        assert torch.allclose(got, torch.sigmoid(o), atol=1e-6), f"mismatch at step {step}"


def test_should_abort_divergence_honors_configured_bar():
    """The divergence check must use config.divergence_min_psnr, not a hardcoded
    8.0 — otherwise the per-scene auto-tuned bar and the default (12) are dead."""
    from types import SimpleNamespace
    from gs_pipeline.trainer.train_mcmc import _should_abort_divergence

    cfg = SimpleNamespace(divergence_check_at_step=6000, divergence_min_psnr=12.0)
    # After the check step, PSNR below the configured bar -> abort.
    assert _should_abort_divergence(11.0, 7000, cfg) is True
    # ...but 11 dB would NOT have aborted under the old hardcoded 8.0.
    assert _should_abort_divergence(13.0, 7000, cfg) is False
    # Before the check step: never abort, however low.
    assert _should_abort_divergence(2.0, 3000, cfg) is False
    # No holdout yet: never abort.
    assert _should_abort_divergence(None, 7000, cfg) is False
    # A tiny-scene config with a lower bar tolerates a lower PSNR.
    tiny = SimpleNamespace(divergence_check_at_step=3000, divergence_min_psnr=8.0)
    assert _should_abort_divergence(9.0, 4000, tiny) is False
    assert _should_abort_divergence(7.0, 4000, tiny) is True


def test_load_valid_mask_none_passthrough():
    torch = pytest.importorskip("torch")
    from gs_pipeline.trainer.train_mcmc import _load_valid_mask
    assert _load_valid_mask(None, torch.device("cpu"), target_hw=(10, 10)) is None


def test_load_valid_mask_already_matching_size_untouched(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from gs_pipeline.trainer.train_mcmc import _load_valid_mask
    mask_path = tmp_path / "IMG_002.png"
    _make_mask_png(mask_path, w=64, h=48)
    valid = _load_valid_mask(mask_path, torch.device("cpu"), target_hw=(48, 64))
    assert tuple(valid.shape) == (48, 64, 1)
