"""Repeatability from sites imaged twice: how often is a rock found again, and at what size?

ESP_035862/035928 and ESP_046707/055146 are orthorectified on the same DTM,
so their pixels line up. Rocks are matched within ``--radius`` metres after
removing the median offset of matched large rocks. For rocks found in the
first image, the share re-found in the second estimates the second image's
completeness at that size (a lower bound: false detections in the first
image are never re-found), and the ratio of matched diameters measures how
repeatable a size is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PAIRS = (("ESP_035862_2195", "ESP_035928_2195"), ("ESP_046707_2220", "ESP_055146_2220"))
SIZE_BINS = ((0.75, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 5.0))
COLS = ["x_m", "y_m", "diameter_m", "height_m", "inside_brain_coral"]


def load(table: Path, centre: tuple[float, float] | None, half_m: float) -> pd.DataFrame:
    df = pd.read_parquet(table, columns=COLS)
    if centre is None:
        centre = (float(df.x_m.median()), float(df.y_m.median()))
    keep = (abs(df.x_m - centre[0]) < half_m) & (abs(df.y_m - centre[1]) < half_m)
    return df[keep].reset_index(drop=True)


def match(a: pd.DataFrame, b: pd.DataFrame, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices into ``b`` for each rock of ``a`` (``len(b)`` when unmatched) and the offset used."""
    tree = cKDTree(b[["x_m", "y_m"]].to_numpy())
    big = a[a.diameter_m >= 1.5][["x_m", "y_m"]].to_numpy()
    d, i = tree.query(big, distance_upper_bound=3.0)
    ok = np.isfinite(d)
    offset = np.median(b[["x_m", "y_m"]].to_numpy()[i[ok]] - big[ok], axis=0)
    d, i = tree.query(a[["x_m", "y_m"]].to_numpy() + offset, distance_upper_bound=radius)
    return np.isfinite(d), i, offset


def pair_report(a: pd.DataFrame, b: pd.DataFrame, radius: float) -> dict:
    ok, idx, offset = match(a, b, radius)
    da = a.diameter_m.to_numpy()
    db = np.full(len(a), np.nan)
    db[ok] = b.diameter_m.to_numpy()[idx[ok]]
    out: dict = {"offset_m": offset.tolist(), "n_a": len(a), "n_b": len(b), "bins": []}
    for lo, hi in SIZE_BINS:
        m = (da >= lo) & (da < hi)
        r = db[m & ok] / da[m & ok]
        out["bins"].append(
            {
                "d_lo_m": lo,
                "d_hi_m": hi,
                "n": int(m.sum()),
                "refound": float(ok[m].mean()) if m.any() else None,
                "d_ratio_median": float(np.median(r)) if len(r) else None,
                "d_ratio_p25": float(np.percentile(r, 25)) if len(r) else None,
                "d_ratio_p75": float(np.percentile(r, 75)) if len(r) else None,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", required=True, help="folder of <scene>_rocks.parquet")
    ap.add_argument("--half-m", type=float, default=1000.0, help="half-width of the central box compared")
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tables = Path(args.tables)
    report = {}
    for first, second in PAIRS:
        a = load(tables / f"{first}_rocks.parquet", None, args.half_m)
        centre = (float(a.x_m.median()), float(a.y_m.median()))
        b = load(tables / f"{second}_rocks.parquet", centre, args.half_m + 5)
        report[f"{first} vs {second}"] = pair_report(a, b, args.radius)
        report[f"{second} vs {first}"] = pair_report(b, a, args.radius)
        print(first, second, flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
