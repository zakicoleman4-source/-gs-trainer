"""Multi-epoch timeline: group per-date Gaussian-splat jobs into one site so the
same view can be compared across capture dates.

Each date is a normal `run_job` output (`scene.ply` + a `world_offset` recorded
by the pipeline for georeferenced captures). Because dates that share a GPS frame
are each offset from world by their own `world_offset`, placing every epoch at
`local + world_offset` aligns them in a shared frame — no ICP required.
"""
from gs_pipeline.timeline.site_manifest import (
    Epoch,
    build_site_manifest,
    epoch_from_report,
    load_site_manifest,
    write_site_manifest,
)

__all__ = [
    "Epoch",
    "build_site_manifest",
    "epoch_from_report",
    "load_site_manifest",
    "write_site_manifest",
]
