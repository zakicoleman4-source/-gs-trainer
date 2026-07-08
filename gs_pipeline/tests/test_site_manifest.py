"""Tests for the timeline site manifest (CPU-only, no torch)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gs_pipeline.timeline.site_manifest import (
    Epoch,
    build_site_manifest,
    epoch_from_report,
    load_site_manifest,
    write_site_manifest,
)


def test_build_sorts_by_date_and_carries_offsets():
    epochs = [
        Epoch(date="2026-03-01", ply="b/scene.ply", world_offset=[1.0, 2.0, 3.0], splat_count=200),
        Epoch(date="2026-01-15", ply="a/scene.ply", world_offset=[1.0, 2.0, 3.0], splat_count=100),
    ]
    m = build_site_manifest("lot", epochs)
    assert m["version"] == 1
    assert m["site"] == "lot"
    assert [e["date"] for e in m["epochs"]] == ["2026-01-15", "2026-03-01"]  # sorted
    assert m["epochs"][0]["world_offset"] == [1.0, 2.0, 3.0]
    assert m["epochs"][1]["splat_count"] == 200


def test_build_rejects_empty_site_and_duplicate_dates():
    with pytest.raises(ValueError):
        build_site_manifest("", [Epoch("2026-01-01", "s.ply")])
    with pytest.raises(ValueError):
        build_site_manifest("lot", [Epoch("2026-01-01", "a.ply"), Epoch("2026-01-01", "b.ply")])


def test_epoch_from_report_reads_world_offset_and_count(tmp_path: Path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "world_offset": [500000.0, 4000000.0, 120.0],
        "final_splat_count": 8_123_456,
    }), encoding="utf-8")
    e = epoch_from_report("2026-03-01", report)
    assert e.date == "2026-03-01"
    assert e.ply == "scene.ply"
    assert e.world_offset == [500000.0, 4000000.0, 120.0]
    assert e.splat_count == 8_123_456


def test_epoch_from_report_missing_file_is_graceful(tmp_path: Path):
    e = epoch_from_report("2026-03-01", tmp_path / "nope.json", ply="d/scene.ply")
    assert e.world_offset is None
    assert e.splat_count is None
    assert e.ply == "d/scene.ply"


def test_write_and_load_roundtrip(tmp_path: Path):
    epochs = [
        Epoch("2026-01-15", "2026-01-15/scene.ply", world_offset=None, splat_count=100),
        Epoch("2026-03-01", "2026-03-01/scene.ply", world_offset=[1, 2, 3], splat_count=200),
    ]
    out = write_site_manifest(tmp_path / "site.json", "downtown", epochs)
    assert out.is_file()
    loaded = load_site_manifest(out)
    assert loaded["site"] == "downtown"
    assert len(loaded["epochs"]) == 2


def test_load_rejects_unknown_version(tmp_path: Path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"version": 999, "epochs": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_site_manifest(p)
