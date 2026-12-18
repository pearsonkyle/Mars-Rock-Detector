"""Ridge/trough height ÷ diameter test (benchmarks/height_by_position.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from height_by_position import position, scene_ratios  # noqa: E402


def test_position_thresholds():
    p = position(pd.Series([1.0, -1.0, 0.0, np.nan]))
    assert p.tolist() == ["ridge", "trough", "mid", ""]


def test_buried_trough_rocks_show_a_lower_ratio_inside_only():
    n = 400
    rows = []
    for region, trough_hd in (("brain_coral", 0.5), ("outside", 1.0)):
        for rel, hd in ((1.5, 1.0), (-1.5, trough_hd)):
            rows.append(
                pd.DataFrame(
                    {
                        "diameter_m": np.full(n, 1.5),
                        "height_m": np.full(n, 1.5 * hd),
                        "rel_elev_m": np.full(n, rel),
                        "region": region,
                        "local_slope_deg": np.full(n, 2.0),
                    }
                )
            )
    out = scene_ratios(pd.concat(rows))
    assert out["bc_trough_over_ridge"] == 0.5
    assert out["out_trough_over_ridge"] == 1.0
    assert out["n_brain_coral_trough"] == n


def test_steep_and_out_of_range_rocks_are_ignored():
    df = pd.DataFrame(
        {
            "diameter_m": [1.5, 2.5, 1.5],
            "height_m": [1.5, 2.5, 1.5],
            "rel_elev_m": [1.0, 1.0, 1.0],
            "region": ["brain_coral"] * 3,
            "local_slope_deg": [2.0, 2.0, 20.0],
        }
    )
    assert scene_ratios(df)["n_brain_coral_ridge"] == 1
