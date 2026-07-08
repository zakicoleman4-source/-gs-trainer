# Timeline — compare two dates from the same view

Multi-epoch comparison: each capture **date** is a normal `run_job` output
(`scene.ply` + a `world_offset` recorded by the pipeline). A small **site
manifest** groups the dated reconstructions; a standalone **compare demo** loads
two of them side-by-side with a synced camera so you can see change over time
from the same viewpoint.

No 4D/deformable training and no Potree integration — dates are separate static
splats, aligned by their shared GPS `world_offset` (`world = local + world_offset`).

## Build a site manifest

```python
from gs_pipeline.timeline import Epoch, epoch_from_report, write_site_manifest

epochs = [
    epoch_from_report("2026-01-15", "runs/jan/report.json", ply="2026-01-15/scene.ply"),
    epoch_from_report("2026-03-01", "runs/mar/report.json", ply="2026-03-01/scene.ply"),
]
write_site_manifest("site.json", "downtown-lot", epochs)
```

`epoch_from_report` pulls `world_offset` and `final_splat_count` from each job's
`report.json`. Epochs are sorted by date; duplicate dates are rejected.

## Try the compare demo

```bash
python -m gs_pipeline.timeline.demo.make_sample        # writes demo/sample_site/
cd gs_pipeline/timeline/demo && python -m http.server 8777
# open http://localhost:8777/timeline_compare.html?site=sample_site/site.json
```

`timeline_compare.html` is self-contained (WebGL point renderer + binary INRIA
`.ply` parser + shared orbit). Left = date A, right = date B; drag either pane to
orbit both, scroll to zoom both. Load a `site.json` via `?site=<url>` or the
button, or drag a `scene.ply` onto each side. Each epoch is placed at
`local + world_offset − refOffset` so dates sharing a GPS frame line up.

Current renderer draws each splat as a colored point (SH-DC → RGB, opacity-dimmed)
— a fast preview for change detection, not full Gaussian rasterization. Swapping
in a real splat rasterizer (or Potree) is a later step.
