"""Build and read the timeline *site manifest* — a small JSON file grouping the
dated Gaussian-splat reconstructions of one place so a viewer can load them all,
place each in the shared world frame, and compare any two from the same camera.

Schema (version 1)::

    {
      "version": 1,
      "site": "downtown-lot",
      "epochs": [
        {"date": "2026-01-15", "ply": "2026-01-15/scene.ply",
         "world_offset": [500000.0, 4000000.0, 120.0], "splat_count": 8123456},
        {"date": "2026-03-01", "ply": "2026-03-01/scene.ply",
         "world_offset": [500000.0, 4000000.0, 120.0], "splat_count": 8340111}
      ]
    }

`world_offset` is the pipeline's georef offset for that date (``world = local +
world_offset``); a viewer translates each epoch's splats by it so dates sharing a
GPS frame line up. It may be ``null`` for a scene that was already near the origin
(no centering applied) — such scenes are assumed to already share a frame.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

MANIFEST_VERSION = 1


@dataclass
class Epoch:
    """One dated reconstruction in a site's timeline."""

    date: str                                   # ISO date, e.g. "2026-03-01"
    ply: str                                    # path/URL to that date's scene.ply
    world_offset: Optional[list] = None         # [x,y,z] georef offset, or None
    splat_count: Optional[int] = None           # splats after filtering (display)

    def to_dict(self) -> dict:
        return asdict(self)


def epoch_from_report(date: str, report_json: Path, *, ply: Optional[str] = None) -> Epoch:
    """Build an :class:`Epoch` from a job's ``report.json``.

    Reads ``world_offset`` (written by the pipeline for georeferenced scenes) and
    ``final_splat_count`` when present. ``ply`` defaults to a ``scene.ply``
    sibling of the report, expressed relative to the report's parent so the
    manifest stays portable.
    """
    report_json = Path(report_json)
    data = {}
    if report_json.is_file():
        try:
            data = json.loads(report_json.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            data = {}
    resolved_ply = ply if ply is not None else "scene.ply"
    return Epoch(
        date=date,
        ply=resolved_ply,
        world_offset=data.get("world_offset"),
        splat_count=data.get("final_splat_count"),
    )


def build_site_manifest(site: str, epochs: list) -> dict:
    """Return a JSON-serializable site manifest, epochs sorted by date ascending.

    Raises ``ValueError`` on an empty site name or duplicate dates (a timeline
    with two reconstructions labelled the same date is ambiguous to compare).
    """
    if not site or not site.strip():
        raise ValueError("site name must be non-empty")
    dates = [e.date for e in epochs]
    dupes = {d for d in dates if dates.count(d) > 1}
    if dupes:
        raise ValueError(f"duplicate epoch dates: {sorted(dupes)}")
    ordered = sorted(epochs, key=lambda e: e.date)
    return {
        "version": MANIFEST_VERSION,
        "site": site,
        "epochs": [e.to_dict() for e in ordered],
    }


def write_site_manifest(path: Path, site: str, epochs: list) -> Path:
    """Build and atomically write a site manifest to ``path``. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_site_manifest(site, epochs)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_site_manifest(path: Path) -> dict:
    """Load a site manifest, validating its version and shape."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != MANIFEST_VERSION:
        raise ValueError(f"unsupported manifest version: {data.get('version')}")
    if "epochs" not in data or not isinstance(data["epochs"], list):
        raise ValueError("manifest missing 'epochs' list")
    return data
