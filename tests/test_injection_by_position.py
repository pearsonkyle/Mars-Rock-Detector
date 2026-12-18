"""Planted-rock recovery split by ridge and trough (benchmarks/injection_by_position.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from injection_by_position import position_recovery  # noqa: E402


def _rocks(region: str, rel: float, n: int, found: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": region,
            "diameter_m": 1.0,
            "rel_elev_m": rel,
            "recovered": [True] * found + [False] * (n - found),
        }
    )


def test_trough_recovery_relative_to_outside():
    df = pd.concat(
        [
            _rocks("brain_coral", 1.5, 100, 60),
            _rocks("brain_coral", -1.5, 100, 30),
            _rocks("outside", 1.5, 100, 50),
            _rocks("outside", -1.5, 100, 50),
            _rocks("brain_coral", 0.0, 100, 0),  # mid ground is ignored
            _rocks("outside", np.nan, 100, 0),  # off the DTM is ignored
        ]
    )
    out = position_recovery(df)
    assert out["brain_coral"]["ridge"]["recovery"] == 0.6
    assert out["brain_coral"]["trough"]["planted"] == 100
    assert out["brain_coral"]["trough_over_ridge"] == 0.5
    assert out["outside"]["trough_over_ridge"] == 1.0
    assert out["double_ratio"] == 0.5


def test_missing_position_gives_none():
    out = position_recovery(_rocks("brain_coral", 1.5, 10, 5))
    assert out["brain_coral"]["trough_over_ridge"] is None
    assert out["double_ratio"] is None
