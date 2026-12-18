"""Slope-matched ratio used for the latitude test (benchmarks/latitude_trend.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from latitude_trend import centre_latitude, slope_matched  # noqa: E402


def _areas() -> pd.DataFrame:
    rows = []
    for reg, a in (("brain_coral", (9.0, 1.0)), ("outside", (1.0, 9.0))):
        for lo, km2 in zip((0.0, 1.0), a, strict=True):
            rows.append({"region": reg, "bin_lo_deg": lo, "bin_hi_deg": lo + 1, "terrain_km2": km2})
    return pd.DataFrame(rows)


def _rocks(reg: str, slope: float, n: int, d: float = 1.5) -> pd.DataFrame:
    return pd.DataFrame({"region": reg, "slope_deg": np.full(n, slope), "diameter_m": d})


def test_matching_removes_a_slope_confound():
    # density 100/km2 on flat ground, 1000/km2 on steeper ground, same in both regions
    rocks = pd.concat(
        [
            _rocks("brain_coral", 0.5, 900),
            _rocks("brain_coral", 1.5, 1000),
            _rocks("outside", 0.5, 100),
            _rocks("outside", 1.5, 9000),
        ]
    )
    out = slope_matched(rocks, _areas(), 1.0)
    assert out["raw"] < 0.3
    assert abs(out["matched"] - 1.0) < 1e-9


def test_small_rocks_are_left_out():
    rocks = pd.concat(
        [_rocks("brain_coral", 0.5, 90), _rocks("outside", 0.5, 10), _rocks("brain_coral", 0.5, 500, d=0.8)]
    )
    assert slope_matched(rocks, _areas(), 1.0)["n_brain_coral"] == 90


def test_centre_latitude():
    meta = {
        "image_transform": [0.25, 0, 0, 0, -0.25, 59274.0 * 40.0 + 1000.0],
        "image_shape": [8000, 100],
        "scale_m": 0.25,
    }
    assert abs(centre_latitude(meta) - 40.0) < 0.01
