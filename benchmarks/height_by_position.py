"""Rock height ÷ diameter on ridges and in troughs, inside and outside brain coral, per scene.

A burial test: if fine material fills brain coral troughs, rocks there should stand
lower (smaller height ÷ diameter from the shadow) than rocks on ridges, beyond the
same ridge/trough contrast outside. Rocks of 1-2 m on ground under 10° local slope;
ridge/trough = more than 0.9 m above/below the 100 m plane (as in draft_observables.py).
Heights depend on the sun angle, so only within-scene ratios are compared.

    python benchmarks/height_by_position.py --runs runs/ --out benchmarks/results/height_by_position.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RIDGE_M = 0.9
COLS = ["diameter_m", "height_m", "rel_elev_m", "region", "local_slope_deg"]


def position(rel_elev_m: pd.Series) -> np.ndarray:
    """'ridge', 'trough' or 'mid' from height above the local plane; '' where unknown."""
    return np.select(
        [rel_elev_m >= RIDGE_M, rel_elev_m <= -RIDGE_M, rel_elev_m.notna()], ["ridge", "trough", "mid"], ""
    )


def scene_ratios(rocks: pd.DataFrame) -> dict:
    """Median height ÷ diameter by region and position, with counts."""
    r = rocks[
        (rocks.diameter_m >= 1.0)
        & (rocks.diameter_m < 2.0)
        & np.isfinite(rocks.height_m)
        & (rocks.local_slope_deg < 10)
    ]
    r = r.assign(hd=r.height_m / r.diameter_m, pos=position(r.rel_elev_m))
    out: dict = {}
    for reg in ("brain_coral", "outside"):
        for p in ("ridge", "trough"):
            v = r[(r.region == reg) & (r.pos == p)].hd
            out[f"{reg}_{p}"] = float(v.median()) if len(v) else np.nan
            out[f"n_{reg}_{p}"] = int(len(v))
    out["bc_trough_over_ridge"] = out["brain_coral_trough"] / out["brain_coral_ridge"]
    out["out_trough_over_ridge"] = out["outside_trough"] / out["outside_ridge"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for f in sorted(Path(args.runs).glob("*/analysis_100m/rocks_with_terrain.csv")):
        rows.append({"scene": f.parts[-3], **scene_ratios(pd.read_csv(f, usecols=COLS))})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string())
    print(
        "median trough/ridge: brain coral",
        round(df.bc_trough_over_ridge.median(), 3),
        "outside",
        round(df.out_trough_over_ridge.median(), 3),
    )


if __name__ == "__main__":
    main()
