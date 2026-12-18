"""Scoring of whole-tile labels: precision and completeness by size."""

from __future__ import annotations

import pytest

from rockdetector.tiles import SIZE_BINS, parse_tile_labels, score_tiles, training_points

MANIFEST = {
    "size": 192,
    "tiles": [
        {
            "id": "A_0_0",
            "scene": "A",
            "inside": True,
            "scale_m": 0.25,
            "rocks": [[10, 10, 0.8], [20, 20, 0.9], [30, 30, 1.2], [40, 40, 2.0]],
        },
        {"id": "B_0_0", "scene": "B", "inside": False, "scale_m": 0.25, "rocks": [[5, 5, 1.1]]},
        {"id": "C_0_0", "scene": "C", "inside": False, "scale_m": 0.25, "rocks": [[5, 5, 1.1]]},
    ],
}
LABELS = {
    "A_0_0": {
        "done": True,
        "verdicts": {"0": "rock", "1": "not", "2": "rock", "3": "unsure"},
        "added": [[50, 60, 0.8], [70, 80, None]],
    },
    "B_0_0": {"done": True, "verdicts": {"0": "rock"}, "added": [[100, 100, 1.3]]},
    "C_0_0": {"done": False, "verdicts": {"0": "not"}, "added": []},
}


def test_only_finished_tiles_count() -> None:
    s = score_tiles(MANIFEST, parse_tile_labels(LABELS))
    assert set(s["tiles"]) == {"A_0_0", "B_0_0"}


def test_precision_and_completeness_by_size() -> None:
    s = score_tiles(MANIFEST, parse_tile_labels(LABELS))
    bins = {b["d_lo_m"]: b for b in s["by_size"]}
    small = bins[SIZE_BINS[0][0]]  # 0.75-1.0 m: one rock confirmed, one rejected, one missed
    assert small["confirmed"] == 1 and small["rejected"] == 1 and small["missed"] == 1
    assert small["precision"] == pytest.approx(0.5)
    assert small["completeness"] == pytest.approx(0.5)
    mid = bins[1.0]  # 1.0-1.5 m: two confirmed (A, B), one missed (B, 1.3 m)
    assert mid["completeness"] == pytest.approx(2 / 3)
    assert s["missed_unsized"] == 1
    assert s["unsure"] == 1


def test_by_region() -> None:
    s = score_tiles(MANIFEST, parse_tile_labels(LABELS))
    assert s["by_region"]["brain_coral"]["true_rocks"] == 2 + 2  # confirmed + missed on tile A
    assert s["by_region"]["outside"]["true_rocks"] == 1 + 1


def test_training_points() -> None:
    pts = training_points(MANIFEST, parse_tile_labels(LABELS))
    pos = [p for p in pts if p["label"] == 1]
    neg = [p for p in pts if p["label"] == 0]
    assert len(pos) == 2 + 2 + 1 + 1  # confirmed and added rocks on finished tiles
    assert len(neg) == 1  # the rejected detection on tile A; tile C is unfinished
    assert all({"scene", "row", "col"} <= set(p) for p in pts)


def test_rejects_bad_verdicts() -> None:
    with pytest.raises(ValueError):
        parse_tile_labels({"A_0_0": {"done": True, "verdicts": {"0": "maybe"}, "added": []}})
