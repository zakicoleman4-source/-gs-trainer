"""Self-contained per-job results page (``viewer.html``).

Written into the output folder next to ``scene.ply`` / ``scene.splat`` /
``scene_orbit.mp4``.  A client can double-click it to get a polished summary of
their scene: the cinematic orbit video, the quality metrics, one-click
downloads, and a hand-off button that opens the scene in **SuperSplat** for full
interactive orbiting.

Why an HTML summary rather than a hand-rolled WebGL splat renderer: a correct,
performant Gaussian-splat renderer (depth sort, covariance projection, blending)
cannot be validated headless in CI, and a subtly-wrong one renders blank or
"blobby" — the exact "doesn't work / not impressive" failure we're avoiding.
This page instead references files by relative path (robust, lightweight) and
delegates *interactive* rendering to SuperSplat, a proven viewer.  It is pure
string generation with **no external network dependencies of its own** (the only
outbound link is the user-initiated SuperSplat button), so it is fully unit
tested.
"""
from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)

# Proven, hosted interactive Gaussian-splat editor/viewer. Opened only when the
# user clicks the button; the page works fully offline without it.
SUPERSPLAT_URL = "https://superspl.at/editor"


@dataclass
class DownloadItem:
    label: str          # human label ("Splat scene (PLY)")
    filename: str       # relative filename in the same folder ("scene.ply")
    note: str = ""      # small caption ("SuperSplat / Polycam compatible")
    size_bytes: Optional[int] = None


@dataclass
class ViewerContext:
    title: str = "Gaussian Splat"
    psnr_db: Optional[float] = None
    ssim: Optional[float] = None
    splat_count: Optional[int] = None
    orbit_mp4: Optional[str] = None      # relative filename, or None
    primary_splat_file: Optional[str] = None  # filename to send to SuperSplat
    downloads: list[DownloadItem] = field(default_factory=list)


def _fmt_int(n: Optional[int]) -> str:
    return f"{n:,}" if isinstance(n, int) else "—"


def _fmt_bytes(n: Optional[int]) -> str:
    if not isinstance(n, int) or n < 0:
        return ""
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024
    return f"{val:.1f} GB"


def _metric_tiles(ctx: ViewerContext) -> str:
    tiles: list[tuple[str, str]] = []
    if ctx.psnr_db is not None:
        tiles.append((f"{ctx.psnr_db:.1f} dB", "Holdout PSNR"))
    if ctx.ssim is not None:
        tiles.append((f"{ctx.ssim:.3f}", "Holdout SSIM"))
    if ctx.splat_count is not None:
        tiles.append((_fmt_int(ctx.splat_count), "Gaussians"))
    if not tiles:
        return ""
    cells = "\n".join(
        f'      <div class="tile"><div class="tile-val">{html.escape(v)}</div>'
        f'<div class="tile-lbl">{html.escape(l)}</div></div>'
        for v, l in tiles
    )
    return f'    <div class="tiles">\n{cells}\n    </div>'


def _video_block(ctx: ViewerContext) -> str:
    if not ctx.orbit_mp4:
        return (
            '    <div class="novideo">Orbit preview unavailable for this job '
            "(ffmpeg missing or render skipped).</div>"
        )
    src = html.escape(ctx.orbit_mp4, quote=True)
    return (
        '    <video class="orbit" autoplay loop muted playsinline controls '
        f'src="{src}"></video>'
    )


def _download_cards(ctx: ViewerContext) -> str:
    if not ctx.downloads:
        return ""
    cards = []
    for d in ctx.downloads:
        size = _fmt_bytes(d.size_bytes)
        size_html = f'<span class="dl-size">{html.escape(size)}</span>' if size else ""
        note_html = (
            f'<span class="dl-note">{html.escape(d.note)}</span>' if d.note else ""
        )
        cards.append(
            f'      <a class="dl" href="{html.escape(d.filename, quote=True)}" download>'
            f'<span class="dl-label">{html.escape(d.label)}</span>'
            f"{note_html}{size_html}</a>"
        )
    return '    <div class="downloads">\n' + "\n".join(cards) + "\n    </div>"


def _supersplat_block(ctx: ViewerContext) -> str:
    if not ctx.primary_splat_file:
        return ""
    fn = html.escape(ctx.primary_splat_file)
    return f"""    <div class="interactive">
      <a class="ss-btn" href="{SUPERSPLAT_URL}" target="_blank" rel="noopener">
        Open interactively in SuperSplat &rarr;
      </a>
      <p class="ss-hint">Click, then drag <code>{fn}</code> from this folder onto
      the SuperSplat window to orbit, inspect and clean your scene in the browser.</p>
    </div>"""


def render_results_html(ctx: ViewerContext) -> str:
    """Return a complete, self-contained results page as an HTML string."""
    title = html.escape(ctx.title or "Gaussian Splat")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — gs-trainer results</title>
<style>
  :root {{
    --bg: #0e1116; --panel: #171b22; --edge: #262c36; --fg: #e8ecf1;
    --muted: #9aa4b2; --accent: #6ea8fe; --accent2: #8b7bf0;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg:#f5f7fa; --panel:#ffffff; --edge:#e3e8ef; --fg:#1a1f27;
             --muted:#5a6472; --accent:#2563eb; --accent2:#6d5bd0; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
    font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }}
  header h1 {{ margin:0 0 4px; font-size: 1.6rem; letter-spacing:-0.01em; }}
  header .sub {{ color:var(--muted); margin-bottom: 24px; }}
  .tiles {{ display:flex; flex-wrap:wrap; gap:12px; margin: 4px 0 24px; }}
  .tile {{ flex:1 1 130px; background:var(--panel); border:1px solid var(--edge);
    border-radius:12px; padding:16px 18px; }}
  .tile-val {{ font-size:1.5rem; font-weight:650; letter-spacing:-0.02em;
    background:linear-gradient(90deg,var(--accent),var(--accent2));
    -webkit-background-clip:text; background-clip:text; color:transparent; }}
  .tile-lbl {{ color:var(--muted); font-size:.82rem; margin-top:2px; }}
  video.orbit {{ width:100%; border-radius:14px; border:1px solid var(--edge);
    background:#000; display:block; }}
  .novideo {{ background:var(--panel); border:1px dashed var(--edge);
    border-radius:14px; padding:40px; text-align:center; color:var(--muted); }}
  h2 {{ font-size:1.05rem; margin:32px 0 12px; }}
  .interactive {{ background:var(--panel); border:1px solid var(--edge);
    border-radius:14px; padding:20px; margin-top:20px; }}
  .ss-btn {{ display:inline-block; padding:11px 18px; border-radius:10px;
    background:linear-gradient(90deg,var(--accent),var(--accent2)); color:#fff;
    text-decoration:none; font-weight:600; }}
  .ss-hint {{ color:var(--muted); font-size:.9rem; margin:12px 0 0; }}
  code {{ background:var(--edge); padding:1px 6px; border-radius:5px; font-size:.85em; }}
  .downloads {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
    gap:12px; }}
  a.dl {{ display:flex; flex-direction:column; gap:2px; text-decoration:none;
    color:var(--fg); background:var(--panel); border:1px solid var(--edge);
    border-radius:12px; padding:14px 16px; transition:border-color .15s; }}
  a.dl:hover {{ border-color:var(--accent); }}
  .dl-label {{ font-weight:600; }}
  .dl-note {{ color:var(--muted); font-size:.8rem; }}
  .dl-size {{ color:var(--muted); font-size:.78rem; margin-top:4px; }}
  footer {{ color:var(--muted); font-size:.8rem; margin-top:40px;
    border-top:1px solid var(--edge); padding-top:16px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{title}</h1>
    <div class="sub">Gaussian Splat &mdash; trained with gs-trainer</div>
  </header>
{_metric_tiles(ctx)}
  <h2>Orbit preview</h2>
{_video_block(ctx)}
{_supersplat_block(ctx)}
  <h2>Downloads</h2>
{_download_cards(ctx)}
  <footer>
    Files are relative to this page &mdash; keep <code>viewer.html</code> in the
    same folder as the scene files. Generated automatically by gs-trainer.
  </footer>
</div>
</body>
</html>
"""


def write_results_viewer(out_path: Path, ctx: ViewerContext) -> Optional[str]:
    """Write ``viewer.html`` for a finished job. Best-effort; never raises."""
    try:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_results_html(ctx), encoding="utf-8")
        _log.info("results viewer written: %s", out_path)
        return str(out_path)
    except Exception as exc:  # pragma: no cover - defensive
        _log.warning("results viewer generation failed: %s", exc)
        return None


def build_context_from_outputs(
    *,
    title: str,
    outbox_dir: Path,
    psnr_db: Optional[float],
    ssim: Optional[float],
    splat_count: Optional[int],
    orbit_mp4: Optional[str],
    timelapse_mp4: Optional[str] = None,
) -> ViewerContext:
    """Assemble a ViewerContext by probing which output files exist on disk.

    ``orbit_mp4`` / ``timelapse_mp4`` may be absolute paths or plain filenames;
    only the basename is referenced so the page stays folder-relative.
    """
    outbox_dir = Path(outbox_dir)

    def _rel_if_exists(name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        base = Path(name).name
        return base if (outbox_dir / base).is_file() else None

    downloads: list[DownloadItem] = []
    candidates = [
        ("scene.ply", "Splat scene (PLY)", "SuperSplat / Polycam / Inria viewers"),
        ("scene.splat", "Compact splat (.splat)", "antimatter15 / web viewers"),
        ("scene_orbit.mp4", "Orbit video (MP4)", "Shareable turntable"),
        ("training_timelapse.mp4", "Training timelapse (MP4)", "Convergence over time"),
        ("report.json", "Quality report (JSON)", "Metrics + settings"),
    ]
    for fn, label, note in candidates:
        fp = outbox_dir / fn
        if fp.is_file():
            try:
                size = fp.stat().st_size
            except OSError:
                size = None
            downloads.append(DownloadItem(label=label, filename=fn, note=note, size_bytes=size))

    primary = "scene.ply" if (outbox_dir / "scene.ply").is_file() else (
        "scene.splat" if (outbox_dir / "scene.splat").is_file() else None
    )

    return ViewerContext(
        title=title,
        psnr_db=psnr_db,
        ssim=ssim,
        splat_count=splat_count,
        orbit_mp4=_rel_if_exists(orbit_mp4),
        primary_splat_file=primary,
        downloads=downloads,
    )
