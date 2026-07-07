"""CPU unit tests for the orbit fly-through pose geometry.

The GPU render + ffmpeg encode are exercised opportunistically (ffmpeg only);
the pose maths — the sole correctness-critical new code — is covered exhaustively
here so a handedness / convention regression fails CI instead of shipping a
mirrored or upside-down video to a client.
"""
from __future__ import annotations

import math
import shutil

import numpy as np
import pytest

from gs_pipeline.trainer import orbit_render as orb


# ---------------------------------------------------------------------------
# look_at_w2c
# ---------------------------------------------------------------------------

def _is_rotation(R: np.ndarray, tol: float = 1e-6) -> bool:
    return (
        np.allclose(R @ R.T, np.eye(3), atol=tol)
        and abs(np.linalg.det(R) - 1.0) < tol
    )


def test_look_at_is_proper_rotation():
    w2c = orb.look_at_w2c([3.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert w2c.shape == (4, 4)
    assert np.allclose(w2c[3], [0, 0, 0, 1])
    assert _is_rotation(w2c[:3, :3])


def test_look_at_recovers_eye_as_center():
    eye = np.array([2.0, 3.0, -4.0])
    w2c = orb.look_at_w2c(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    center = orb.camera_centers_from_w2c(w2c[None])[0]
    assert np.allclose(center, eye, atol=1e-6)


def test_look_at_forward_points_at_target():
    eye = np.array([5.0, 2.0, 1.0])
    target = np.array([0.0, 0.0, 0.0])
    w2c = orb.look_at_w2c(eye, target, [0.0, 1.0, 0.0])
    forward = w2c[2, :3]  # row 2 of R is the world-space forward axis
    expected = target - eye
    expected = expected / np.linalg.norm(expected)
    assert np.allclose(forward, expected, atol=1e-6)


def test_look_at_not_upside_down():
    # Camera up (-R[1]) must have a positive dot with the requested up hint.
    up_hint = np.array([0.0, 1.0, 0.0])
    for eye in ([4.0, 0.0, 0.0], [0.0, 0.5, 5.0], [-3.0, 2.0, -3.0]):
        w2c = orb.look_at_w2c(eye, [0.0, 0.0, 0.0], up_hint)
        cam_up = -w2c[1, :3]
        assert float(np.dot(cam_up, up_hint)) > 0.0


def test_look_at_right_is_not_mirrored():
    # Looking down -Z from +Z with world up +Y, "right" must be +X (standard
    # screen orientation).  A mirrored build would give -X.
    w2c = orb.look_at_w2c([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    right = w2c[0, :3]
    assert np.allclose(right, [1.0, 0.0, 0.0], atol=1e-6)


def test_look_at_straight_down_is_stable():
    # Degenerate: view direction parallel to up. Must still be a valid rotation.
    w2c = orb.look_at_w2c([0.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert _is_rotation(w2c[:3, :3], tol=1e-5)
    forward = w2c[2, :3]
    assert np.allclose(forward, [0.0, -1.0, 0.0], atol=1e-6)


# ---------------------------------------------------------------------------
# center / up extraction (independent of look_at)
# ---------------------------------------------------------------------------

def test_center_extraction_hand_built():
    # Hand-build a w2c with a known rotation and translation.
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    C = np.array([1.0, 2.0, 3.0])
    t = -R @ C
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    got = orb.camera_centers_from_w2c(w2c[None])[0]
    assert np.allclose(got, C, atol=1e-9)


def test_up_vector_extraction():
    w2c = orb.look_at_w2c([4.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    up = orb.camera_up_vectors_from_w2c(w2c[None])[0]
    assert np.isclose(np.linalg.norm(up), 1.0, atol=1e-6)
    assert float(np.dot(up, [0.0, 1.0, 0.0])) > 0.0


# ---------------------------------------------------------------------------
# estimate_scene_frame
# ---------------------------------------------------------------------------

def _ring_cameras(n=12, radius=4.0, height=1.0, up=(0.0, 1.0, 0.0), center=(0.0, 0.0, 0.0)):
    """A ring of cameras looking at `center`, giving known orbit geometry."""
    up = np.array(up, dtype=float)
    center = np.array(center, dtype=float)
    # Build an in-plane basis ⊥ up.
    e1 = np.array([1.0, 0.0, 0.0])
    e1 = e1 - np.dot(e1, up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    w2cs = []
    for i in range(n):
        th = 2 * math.pi * i / n
        eye = center + height * up + radius * (math.cos(th) * e1 + math.sin(th) * e2)
        w2cs.append(orb.look_at_w2c(eye, center, up))
    return np.stack(w2cs)


def test_estimate_scene_frame_recovers_geometry():
    # Cameras ring at height 1.0 above content centred at the origin.
    w2c = _ring_cameras(n=16, radius=4.0, height=1.0)
    content = np.zeros((10, 3))  # content centroid at origin
    frame = orb.estimate_scene_frame(w2c, content_points=content)
    assert np.allclose(frame.target, [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(frame.up, [0.0, 1.0, 0.0], atol=1e-6)
    assert np.isclose(frame.radius, 4.0, atol=1e-6)
    assert np.isclose(frame.height, 1.0, atol=1e-6)


def test_estimate_scene_frame_no_content_targets_camera_centroid():
    # Without content points, the target is the camera centroid (on the up axis
    # at the cameras' mean height), so orbit height-above-target collapses to ~0.
    w2c = _ring_cameras(n=16, radius=4.0, height=1.0)
    frame = orb.estimate_scene_frame(w2c)
    assert np.allclose(frame.target, [0.0, 1.0, 0.0], atol=1e-6)
    assert np.isclose(frame.radius, 4.0, atol=1e-6)
    assert np.isclose(frame.height, 0.0, atol=1e-6)


def test_estimate_scene_frame_uses_content_centroid():
    w2c = _ring_cameras(n=12, radius=5.0, center=(0.0, 0.0, 0.0))
    pts = np.random.default_rng(0).normal(size=(500, 3)) * 0.1 + np.array([2.0, 0.0, -1.0])
    frame = orb.estimate_scene_frame(w2c, content_points=pts)
    # Target should track the content median, not the camera centroid (origin).
    assert np.allclose(frame.target, [2.0, 0.0, -1.0], atol=0.1)


def test_estimate_scene_frame_empty_raises():
    with pytest.raises(ValueError):
        orb.estimate_scene_frame(np.zeros((0, 4, 4)))


# ---------------------------------------------------------------------------
# orbit_w2c_path
# ---------------------------------------------------------------------------

def test_orbit_path_constant_radius_and_looks_inward():
    w2c = _ring_cameras(n=10, radius=3.0, height=0.5)
    frame = orb.estimate_scene_frame(w2c, content_points=np.zeros((10, 3)))
    n = 60
    path = orb.orbit_w2c_path(frame, n)
    assert len(path) == n
    centers = orb.camera_centers_from_w2c(np.stack(path))
    rel = centers - frame.target
    # In-plane radius constant.
    heights = rel @ frame.up
    in_plane = rel - np.outer(heights, frame.up)
    radii = np.linalg.norm(in_plane, axis=1)
    assert np.allclose(radii, 3.0, atol=1e-5)
    assert np.allclose(heights, 0.5, atol=1e-5)
    # Every camera looks at the target.
    for w, c in zip(path, centers):
        forward = w[2, :3]
        want = frame.target - c
        want = want / np.linalg.norm(want)
        assert np.allclose(forward, want, atol=1e-5)


def test_orbit_path_radius_and_height_scale():
    w2c = _ring_cameras(n=8, radius=2.0, height=1.0)
    frame = orb.estimate_scene_frame(w2c, content_points=np.zeros((10, 3)))
    path = orb.orbit_w2c_path(frame, 20, radius_scale=2.0, height_scale=3.0)
    centers = orb.camera_centers_from_w2c(np.stack(path))
    rel = centers - frame.target
    heights = rel @ frame.up
    in_plane = rel - np.outer(heights, frame.up)
    assert np.allclose(np.linalg.norm(in_plane, axis=1), 4.0, atol=1e-5)
    assert np.allclose(heights, 3.0, atol=1e-5)


def test_orbit_path_frame_zero_matches_start_dir():
    w2c = _ring_cameras(n=12, radius=4.0, height=0.0)
    frame = orb.estimate_scene_frame(w2c)
    path = orb.orbit_w2c_path(frame, 36)
    c0 = orb.camera_centers_from_w2c(path[0][None])[0]
    dir0 = (c0 - frame.target)
    dir0 = dir0 / np.linalg.norm(dir0)
    assert np.allclose(dir0, frame.start_dir, atol=1e-5)


def test_orbit_path_invalid_n_raises():
    frame = orb.SceneFrame(
        target=np.zeros(3), up=np.array([0.0, 1.0, 0.0]),
        radius=1.0, height=0.0, start_dir=np.array([1.0, 0.0, 0.0]),
    )
    with pytest.raises(ValueError):
        orb.orbit_w2c_path(frame, 0)


# ---------------------------------------------------------------------------
# intrinsics
# ---------------------------------------------------------------------------

def test_synth_intrinsics_center_and_fov():
    W, H = 1280, 720
    fov = math.radians(60.0)
    K = orb.synth_intrinsics(W, H, fov)
    assert np.isclose(K[0, 2], W / 2)
    assert np.isclose(K[1, 2], H / 2)
    assert np.isclose(K[0, 0], K[1, 1])  # square pixels
    recovered = 2.0 * math.atan(0.5 * H / K[1, 1])
    assert np.isclose(recovered, fov, atol=1e-9)


def test_median_camera_fov_y():
    # Two cameras with fy giving 40deg and 60deg vertical FoV; median of 2 = mean.
    H = 1000.0
    fy_40 = 0.5 * H / math.tan(math.radians(20.0))
    fy_60 = 0.5 * H / math.tan(math.radians(30.0))
    K = np.zeros((2, 3, 3))
    K[0, 1, 1] = fy_40
    K[1, 1, 1] = fy_60
    heights = np.array([H, H])
    fov = orb.median_camera_fov_y(K, heights)
    assert math.radians(40.0) <= fov <= math.radians(60.0)


def test_median_camera_fov_y_all_invalid_fallback():
    K = np.zeros((3, 3, 3))
    heights = np.zeros(3)
    fov = orb.median_camera_fov_y(K, heights)
    assert np.isclose(fov, math.radians(50.0))


# ---------------------------------------------------------------------------
# ffmpeg encode
# ---------------------------------------------------------------------------

def test_frames_to_mp4_no_frames_returns_false(tmp_path):
    assert orb.frames_to_mp4([], tmp_path / "out.mp4") is False


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_frames_to_mp4_encodes(tmp_path):
    from PIL import Image
    frames = []
    for i in range(6):
        arr = np.full((64, 64, 3), i * 30, dtype=np.uint8)
        fp = tmp_path / f"f_{i:03d}.png"
        Image.fromarray(arr).save(fp)
        frames.append(fp)
    out = tmp_path / "orbit.mp4"
    assert orb.frames_to_mp4(frames, out, fps=10) is True
    assert out.is_file() and out.stat().st_size > 0
