"""Cinematic orbit fly-through of the final splat.

After training finishes, the pipeline renders a smooth camera orbit around the
scene and encodes it to ``scene_orbit.mp4``.  This is the single highest
"perceived value per engineering hour" deliverable: a client gets a polished
turntable video of their scene with zero extra clicks.

Design goals (why this is robust across wildly different captures):

* **Geometry is derived from the actual training cameras**, never hard-coded.
  The orbit centre is the scene content centroid, the orbit *up* axis is the
  mean of the cameras' own up vectors, and the orbit radius/height are the mean
  of the cameras' radius/height around that centroid.  A tabletop object scan, a
  building exterior and a drone strip therefore each get a sensibly framed orbit
  without any per-scene tuning.
* **The camera convention matches the trainer exactly** (OpenCV world-to-camera:
  rows of ``R`` are ``[right, down, forward]``; ``forward = R[2]``,
  ``up = -R[1]``).  Getting this wrong yields mirrored / upside-down video, so
  the pose maths is pure-numpy and unit-tested independently of the GPU.
* **Rendering reuses the proven ``render_view``** path; MP4 assembly reuses the
  same ffmpeg concat pattern as the training timelapse.  The only genuinely new,
  correctness-critical code is the pose generation below, which is fully covered
  by CPU tests.

All GPU work is behind lazy ``torch`` / ``gsplat`` imports so this module loads
cleanly on CPU CI.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

_log = logging.getLogger(__name__)

_EPS = 1e-8


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class OrbitConfig:
    enabled: bool = True
    n_frames: int = 120           # frames in one full revolution
    fps: int = 30                 # -> n_frames/fps seconds of video
    width: int = 1280
    height: int = 720
    radius_scale: float = 1.0     # multiply the auto-derived orbit radius
    height_scale: float = 1.0     # multiply the auto-derived orbit height (above centroid)
    fov_deg: Optional[float] = None        # None -> derive vertical FoV from the cameras


# ---------------------------------------------------------------------------
# Pure-numpy geometry (unit-tested; no torch)
# ---------------------------------------------------------------------------

def _normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.clip(n, _EPS, None)


def camera_centers_from_w2c(w2c: np.ndarray) -> np.ndarray:
    """World-space camera centres from a stack of world-to-camera matrices.

    ``w2c`` is ``(M, 4, 4)``.  For ``p_cam = R p_world + t`` the centre is
    ``C = -R^T t``.  Returns ``(M, 3)``.
    """
    w2c = np.asarray(w2c, dtype=np.float64)
    R = w2c[:, :3, :3]
    t = w2c[:, :3, 3]
    # C_i = -R_i^T t_i
    return -np.einsum("mji,mj->mi", R, t)


def camera_up_vectors_from_w2c(w2c: np.ndarray) -> np.ndarray:
    """World-space "up" vector of each camera (``-R[1]``, since row 1 is *down*)."""
    w2c = np.asarray(w2c, dtype=np.float64)
    return -w2c[:, 1, :3]


def look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """World-to-camera (4x4) for a camera at ``eye`` looking at ``target``.

    OpenCV convention: rows of the rotation are ``[right, down, forward]`` and
    ``forward`` points from the eye toward the target.  ``up`` is the world "up"
    hint (the resulting camera's up, ``-R[1]``, will have a positive dot with it,
    i.e. the frame is never upside-down).  Handles the degenerate case where the
    view direction is parallel to ``up`` (straight up / down) by swapping in an
    alternate up axis.
    """
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = _normalize(np.asarray(up, dtype=np.float64).reshape(3), axis=0)

    forward = _normalize(target - eye, axis=0)

    # Guard against forward ∥ up (cross product collapses).
    if abs(float(np.dot(forward, up))) > 0.999:
        alt = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(forward, alt))) > 0.999:
            alt = np.array([0.0, 0.0, 1.0])
        up = alt

    # right = down × forward, with down ≈ -up  ->  right = (-up) × forward
    right = _normalize(np.cross(-up, forward), axis=0)
    down = np.cross(forward, right)  # re-orthogonalised; already unit length

    R = np.stack([right, down, forward], axis=0)  # rows = camera axes in world
    t = -R @ eye
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


@dataclass
class SceneFrame:
    """The orbit geometry derived from the cameras + content."""
    target: np.ndarray   # (3,) orbit centre / look-at point
    up: np.ndarray       # (3,) unit orbit up axis
    radius: float        # orbit radius in the plane ⊥ up
    height: float        # signed height of the orbit plane above target along up
    start_dir: np.ndarray  # (3,) unit in-plane direction of frame 0


def estimate_scene_frame(
    w2c: np.ndarray,
    content_points: Optional[np.ndarray] = None,
) -> SceneFrame:
    """Derive orbit centre / up / radius / height from the training cameras.

    ``content_points`` (e.g. the Gaussian means, ``(P, 3)``) sets the look-at
    target when available — the *content* centroid frames far better than the
    camera centroid for object scans.  Falls back to the camera centroid.
    """
    w2c = np.asarray(w2c, dtype=np.float64)
    if w2c.ndim != 3 or w2c.shape[1:] != (4, 4):
        raise ValueError(f"w2c must be (M, 4, 4); got {w2c.shape}")
    if w2c.shape[0] == 0:
        raise ValueError("need at least one camera to estimate an orbit")

    centers = camera_centers_from_w2c(w2c)             # (M, 3)
    ups = camera_up_vectors_from_w2c(w2c)              # (M, 3)

    up = _normalize(ups.mean(axis=0), axis=0)
    if not np.all(np.isfinite(up)) or np.linalg.norm(up) < _EPS:
        up = np.array([0.0, 1.0, 0.0])  # last-ditch fallback

    if content_points is not None and len(content_points) > 0:
        pts = np.asarray(content_points, dtype=np.float64)
        target = np.median(pts, axis=0)  # median: robust to stray far splats
    else:
        target = centers.mean(axis=0)

    rel = centers - target                              # (M, 3)
    heights = rel @ up                                  # signed distance along up
    in_plane = rel - np.outer(heights, up)              # component ⊥ up
    radii = np.linalg.norm(in_plane, axis=1)

    radius = float(np.mean(radii))
    if radius < _EPS:
        # Degenerate (all cameras on the up axis): fall back to mean |rel|.
        radius = float(np.mean(np.linalg.norm(rel, axis=1))) or 1.0
    height = float(np.mean(heights))

    # Frame-0 direction: mean in-plane camera direction, so the video opens on a
    # viewpoint close to a real captured angle.  Fall back to an arbitrary basis
    # vector if the cameras are radially symmetric (mean cancels out).
    mean_dir = in_plane.mean(axis=0)
    if np.linalg.norm(mean_dir) < _EPS * radius:
        seed = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(seed, up))) > 0.9:
            seed = np.array([0.0, 0.0, 1.0])
        mean_dir = seed - np.dot(seed, up) * up
    start_dir = _normalize(mean_dir, axis=0)

    return SceneFrame(target=target, up=up, radius=radius, height=height,
                      start_dir=start_dir)


def orbit_w2c_path(
    frame: SceneFrame,
    n_frames: int,
    *,
    radius_scale: float = 1.0,
    height_scale: float = 1.0,
    elevation: Optional[float] = None,
) -> list[np.ndarray]:
    """Generate ``n_frames`` world-to-camera matrices for one full revolution.

    The cameras ride a circle of radius ``frame.radius * radius_scale`` in the
    plane perpendicular to ``frame.up``, at height ``elevation`` (defaults to
    ``frame.height * height_scale``) above the target, each looking at the
    target.  The path is closed (frame N == frame 0 direction) so the encoded
    video loops seamlessly.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")

    up = _normalize(frame.up, axis=0)
    e1 = _normalize(frame.start_dir - np.dot(frame.start_dir, up) * up, axis=0)
    e2 = np.cross(up, e1)  # right-handed in-plane basis

    radius = frame.radius * float(radius_scale)
    h = float(elevation) if elevation is not None else frame.height * float(height_scale)
    base = frame.target + h * up

    path: list[np.ndarray] = []
    for i in range(n_frames):
        theta = 2.0 * math.pi * i / n_frames
        offset = radius * (math.cos(theta) * e1 + math.sin(theta) * e2)
        eye = base + offset
        path.append(look_at_w2c(eye, frame.target, up))
    return path


def synth_intrinsics(width: int, height: int, fov_y_rad: float) -> np.ndarray:
    """Pinhole intrinsics for a synthetic orbit camera (centred principal point)."""
    fov_y_rad = float(np.clip(fov_y_rad, math.radians(5.0), math.radians(120.0)))
    fy = 0.5 * height / math.tan(0.5 * fov_y_rad)
    fx = fy  # square pixels
    K = np.array([
        [fx, 0.0, width / 2.0],
        [0.0, fy, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K


def median_camera_fov_y(
    K_per_camera: np.ndarray,
    heights_px: np.ndarray,
) -> float:
    """Median vertical FoV (radians) across the input cameras.

    ``K_per_camera`` is ``(M, 3, 3)``; ``heights_px`` is the pixel height each
    camera was captured/trained at (``(M,)``).  Used so the orbit's framing
    roughly matches the capture instead of an arbitrary lens.
    """
    K = np.asarray(K_per_camera, dtype=np.float64)
    heights_px = np.asarray(heights_px, dtype=np.float64)
    fy = K[:, 1, 1]
    valid = (fy > _EPS) & (heights_px > 0)
    if not np.any(valid):
        return math.radians(50.0)
    fovs = 2.0 * np.arctan(0.5 * heights_px[valid] / fy[valid])
    return float(np.median(fovs))


# ---------------------------------------------------------------------------
# GPU rendering + encode (lazy torch/gsplat; thin wrappers over proven paths)
# ---------------------------------------------------------------------------

def frames_to_mp4(frame_paths: list[Path], out_path: Path, *, fps: int = 30) -> bool:
    """Encode PNG frames into an MP4 via ffmpeg. Returns True on success.

    Mirrors ``train_mcmc._compile_timelapse`` but takes a constant per-frame
    duration (a real fly-through, not a variable-cadence timelapse).
    """
    import shutil
    import subprocess

    if not frame_paths or shutil.which("ffmpeg") is None:
        if not frame_paths:
            _log.warning("orbit encode skipped: no frames")
        else:
            _log.warning("orbit encode skipped: ffmpeg not found on PATH")
        return False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = out_path.parent / "_orbit_list.txt"
    try:
        per_frame = 1.0 / max(fps, 1)
        with list_file.open("w", encoding="utf-8") as f:
            for p in frame_paths:
                f.write(f"file '{Path(p).absolute()}'\n")
                f.write(f"duration {per_frame:.5f}\n")
            f.write(f"file '{Path(frame_paths[-1]).absolute()}'\n")
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                str(out_path),
            ],
            capture_output=True, timeout=600,
        )
        if result.returncode != 0:
            _log.warning("orbit ffmpeg failed (rc=%s): %s", result.returncode,
                         result.stderr.decode("utf-8", "replace")[-500:])
        return result.returncode == 0
    except Exception as exc:
        _log.warning("orbit encode failed: %s", exc)
        return False
    finally:
        list_file.unlink(missing_ok=True)


def render_orbit_video(
    inputs,                     # render_eval.RenderInputs (on the target device)
    *,
    scene,                      # ParsedScene: needs w2c_per_camera, K_per_camera, image sizes
    config: OrbitConfig,
    near_plane: float,
    far_plane: float,
    out_path: Path,
    work_dir: Path,
    content_points: Optional[np.ndarray] = None,
) -> Optional[str]:
    """Render a full orbit of the final splat and encode it to ``out_path``.

    Returns the output path as a string on success, else ``None`` (never raises:
    a failed bonus video must not fail an otherwise-successful job).
    """
    if not config.enabled:
        return None
    try:
        import torch
        from PIL import Image
        from gs_pipeline.trainer.render_eval import render_view

        w2c_all = np.asarray(scene.w2c_per_camera, dtype=np.float64)
        frame = estimate_scene_frame(w2c_all, content_points=content_points)
        path = orbit_w2c_path(
            frame, config.n_frames,
            radius_scale=config.radius_scale, height_scale=config.height_scale,
        )

        # Field of view: explicit override, else derived from the cameras.
        if config.fov_deg is not None:
            fov_y = math.radians(config.fov_deg)
        else:
            heights = _camera_heights_px(scene)
            fov_y = median_camera_fov_y(np.asarray(scene.K_per_camera, dtype=np.float64), heights)
        K_np = synth_intrinsics(config.width, config.height, fov_y)

        device = inputs.means.device
        K_t = torch.from_numpy(K_np).float().to(device)

        frames_dir = Path(work_dir) / "orbit_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_paths: list[Path] = []
        with torch.no_grad():
            for i, w2c in enumerate(path):
                w2c_t = torch.from_numpy(np.asarray(w2c, dtype=np.float64)).float().to(device)
                pred, _ = render_view(
                    inputs, K=K_t, w2c=w2c_t,
                    width=config.width, height=config.height,
                    near_plane=near_plane, far_plane=far_plane,
                )
                arr = (pred.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                fp = frames_dir / f"orbit_{i:04d}.png"
                Image.fromarray(arr).save(fp)
                frame_paths.append(fp)

        if frames_to_mp4(frame_paths, Path(out_path), fps=config.fps):
            _log.info("orbit video written: %s (%d frames)", out_path, len(frame_paths))
            return str(out_path)
        return None
    except Exception as exc:  # pragma: no cover - defensive; bonus feature
        _log.warning("orbit video generation failed: %s", exc)
        return None


def _camera_heights_px(scene) -> np.ndarray:
    """Best-effort per-camera pixel height for FoV estimation.

    Prefers an explicit ``height_per_camera`` / ``image_hw`` on the scene; falls
    back to ``2 * cy`` from each intrinsic matrix (principal point ≈ centre).
    """
    for attr in ("height_per_camera", "heights_px"):
        vals = getattr(scene, attr, None)
        if vals is not None:
            return np.asarray(vals, dtype=np.float64)
    hw = getattr(scene, "image_hw", None)
    if hw is not None:
        arr = np.asarray(hw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 1:
            return arr[:, 0]
    K = np.asarray(scene.K_per_camera, dtype=np.float64)
    return 2.0 * K[:, 1, 2]
