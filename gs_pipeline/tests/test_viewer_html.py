"""CPU unit tests for the self-contained results viewer HTML generator."""
from __future__ import annotations

import re

import pytest

from gs_pipeline.trainer.viewer_html import (
    DownloadItem,
    ViewerContext,
    build_context_from_outputs,
    render_results_html,
    write_results_viewer,
    SUPERSPLAT_URL,
)


def _ctx(**kw) -> ViewerContext:
    base = dict(
        title="Test Scene",
        psnr_db=28.4,
        ssim=0.912,
        splat_count=1_234_567,
        orbit_mp4="scene_orbit.mp4",
        primary_splat_file="scene.ply",
        downloads=[
            DownloadItem("Splat scene (PLY)", "scene.ply", "viewers", 2_000_000),
            DownloadItem("Compact splat", "scene.splat", "", None),
        ],
    )
    base.update(kw)
    return ViewerContext(**base)


def test_render_is_well_formed_html():
    out = render_results_html(_ctx())
    assert out.strip().startswith("<!doctype html>")
    assert "<html" in out and "</html>" in out
    assert out.count("<body") == 1 and out.count("</body>") == 1
    # No unresolved f-string braces leaked into the output.
    assert "{ctx" not in out and "{title}" not in out


def test_metrics_present():
    out = render_results_html(_ctx())
    assert "28.4 dB" in out
    assert "0.912" in out
    assert "1,234,567" in out


def test_video_embedded_when_present():
    out = render_results_html(_ctx(orbit_mp4="scene_orbit.mp4"))
    assert '<video' in out
    assert 'src="scene_orbit.mp4"' in out
    assert '<div class="novideo">' not in out


def test_video_fallback_when_absent():
    out = render_results_html(_ctx(orbit_mp4=None))
    assert "<video" not in out
    assert '<div class="novideo">' in out


def test_supersplat_handoff():
    out = render_results_html(_ctx())
    assert SUPERSPLAT_URL in out
    assert "scene.ply" in out
    # External link opens in a new tab safely.
    assert 'rel="noopener"' in out


def test_no_external_resource_dependencies():
    # The page must be self-contained: no external scripts/styles/images.
    # The only allowed outbound URL is the user-initiated SuperSplat link.
    out = render_results_html(_ctx())
    urls = re.findall(r'https?://[^\s"\'<>]+', out)
    assert set(urls) <= {SUPERSPLAT_URL}, f"unexpected external URLs: {urls}"
    assert "<script" not in out.lower()  # no JS at all


def test_html_escaping_of_title():
    out = render_results_html(_ctx(title='<script>alert("x")</script>'))
    assert "<script>alert" not in out
    assert "&lt;script&gt;" in out


def test_missing_metrics_render_dashes_not_crash():
    ctx = ViewerContext(title="Bare", psnr_db=None, ssim=None, splat_count=None,
                        orbit_mp4=None, downloads=[])
    out = render_results_html(ctx)
    assert "<!doctype html>" in out
    # No metric tiles block when nothing is known (CSS class defs still exist).
    assert '<div class="tiles">' not in out


def test_write_results_viewer(tmp_path):
    out = tmp_path / "viewer.html"
    res = write_results_viewer(out, _ctx())
    assert res == str(out)
    assert out.is_file()
    assert "<!doctype html>" in out.read_text(encoding="utf-8")


def test_build_context_probes_disk(tmp_path):
    (tmp_path / "scene.ply").write_bytes(b"x" * 100)
    (tmp_path / "scene.splat").write_bytes(b"y" * 50)
    (tmp_path / "scene_orbit.mp4").write_bytes(b"z" * 10)
    # report.json intentionally absent -> must not appear.
    ctx = build_context_from_outputs(
        title="Probe", outbox_dir=tmp_path,
        psnr_db=30.0, ssim=0.9, splat_count=42,
        orbit_mp4="/abs/path/scene_orbit.mp4",  # abs path -> basename referenced
    )
    files = {d.filename for d in ctx.downloads}
    assert files == {"scene.ply", "scene.splat", "scene_orbit.mp4"}
    assert ctx.orbit_mp4 == "scene_orbit.mp4"   # relativised
    assert ctx.primary_splat_file == "scene.ply"
    # Sizes were probed.
    ply = next(d for d in ctx.downloads if d.filename == "scene.ply")
    assert ply.size_bytes == 100


def test_build_context_orbit_missing_on_disk(tmp_path):
    (tmp_path / "scene.ply").write_bytes(b"x")
    ctx = build_context_from_outputs(
        title="NoOrbit", outbox_dir=tmp_path,
        psnr_db=None, ssim=None, splat_count=None,
        orbit_mp4="scene_orbit.mp4",  # named but not on disk
    )
    assert ctx.orbit_mp4 is None  # not referenced if file absent
    out = render_results_html(ctx)
    assert "novideo" in out
