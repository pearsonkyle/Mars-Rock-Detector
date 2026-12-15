"""Terrain and rock observables named in the sorted-stone-circle draft, per scene.

1. Rock density by size on ridges against troughs inside brain coral
   (sorting should deplete large rocks in troughs; dust mantling should hide
   the small ones first).
2. Share of brain coral (and outside) ground with slope of 3 degrees or less,
   from plane fits over 10, 30 and 100 m boxes and at the DTM posting.
3. Ridge height, base to crest: highest minus lowest point of the
   100 m-detrended DTM in a 21 m window (about one ridge-trough wavelength).

Reads the run folders written by run_scenes.py.

Usage:
    python benchmarks/draft_observables.py --runs runs/ --out benchmarks/results/draft_observables.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector import analysis  # noqa: E402

RIDGE_M = 0.9  # ridge: more than this above the local 100 m plane; trough: more than this below
SIZE_BINS = {"0.75-1.25 m": (0.75, 1.25), "1.25-1.5 m": (1.25, 1.5), "1.5-3 m": (1.5, 3.0)}
SLOPE_BOXES_M = (10, 30, 100)
MAX_SLOPE = 3.0
RELIEF_WINDOW_M = 21.0
RELIEF_DETREND_M = (100, 30)  # relief is measured after removing planes over these boxes
REGIONS = (("brain_coral", 1), ("outside", 0))


def size_by_position(run: Path) -> dict:
    """Trough ÷ ridge rock density per size class, by region."""
    a = run / "analysis_100m"
    rocks = pd.read_csv(a / "rocks_with_terrain.csv", usecols=["diameter_m", "rel_elev_m", "region"])
    enr = pd.read_csv(a / "elevation_enrichment.csv")
    out: dict = {}
    for region, _ in REGIONS:
        e = enr[enr.region == region]
        area = {
            "trough": e[e.bin_hi_m <= -RIDGE_M].terrain_km2.sum(),
            "ridge": e[e.bin_lo_m >= RIDGE_M].terrain_km2.sum(),
        }
        r = rocks[rocks.region == region]
        where = {"trough": r.rel_elev_m <= -RIDGE_M, "ridge": r.rel_elev_m >= RIDGE_M}
        res: dict = {"area_km2": area}
        for name, (lo, hi) in SIZE_BINS.items():
            size = (r.diameter_m >= lo) & (r.diameter_m < hi)
            n = {p: int((where[p] & size).sum()) for p in where}
            dens = {p: n[p] / area[p] if area[p] > 0 else np.nan for p in n}
            ratio = dens["trough"] / dens["ridge"] if dens["ridge"] else np.nan
            err = ratio * np.sqrt(1 / max(n["trough"], 1) + 1 / max(n["ridge"], 1))
            res[name] = {"n": n, "per_km2": dens, "trough_over_ridge": ratio, "err": err}
        out[region] = res
    return out


def relief_percentiles(relative_elevation: np.ndarray, res: float, grid: np.ndarray) -> dict:
    """Percentiles of max-min relief in a RELIEF_WINDOW_M window, by region."""
    relief = analysis.local_relief(relative_elevation, res, RELIEF_WINDOW_M)
    out = {}
    for region, code in REGIONS:
        v = relief[grid == code]
        v = v[np.isfinite(v)]
        out[region] = {f"p{q}": float(np.percentile(v, q)) for q in (10, 25, 50, 75, 90)} if len(v) else None
    return out


def terrain_observables(run: Path) -> dict:
    """Slope shares and ridge relief from the scene's DTM, by region."""
    paths = json.loads((run / "paths.json").read_text())
    with rasterio.open(paths["jp2"]) as src:
        itf, shape = src.transform, src.shape
    brain = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    with rasterio.open(paths["dem"]) as src:
        dem, dtf, nodata = src.read(1), src.transform, src.nodata
    out: dict = {"dem_posting_m": abs(dtf.a), "slope_le_3deg": {}, "ridge_relief_m": {}}
    grid = None
    for box in sorted(SLOPE_BOXES_M, reverse=True):  # 100 m first: its maps also give the relief
        maps = analysis.terrain_maps(dem, dtf, box_m=box, nodata=nodata)
        if grid is None:
            grid = analysis.terrain_region_grid(maps, itf, shape, brain)
            out["area_km2"] = {r: float((grid == c).sum() * abs(dtf.a) ** 2 / 1e6) for r, c in REGIONS}
            out["slope_le_3deg"]["dtm_posting"] = {
                r: analysis.share_at_most(maps.local_slope_deg, grid, c, MAX_SLOPE) for r, c in REGIONS
            }
        if box in RELIEF_DETREND_M:
            out["ridge_relief_m"][f"detrend_{box}m"] = relief_percentiles(
                maps.relative_elevation, abs(dtf.a), grid
            )
        out["slope_le_3deg"][f"{box}m"] = {
            r: analysis.share_at_most(maps.slope_deg, grid, c, MAX_SLOPE) for r, c in REGIONS
        }
        del maps
        gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    result = json.loads(out.read_text()) if out.exists() else {}
    for run in sorted(p for p in Path(args.runs).iterdir() if (p / "paths.json").exists()):
        if "detrend_30m" in result.get(run.name, {}).get("ridge_relief_m", {}):
            continue
        result[run.name] = {"size_by_position": size_by_position(run), **terrain_observables(run)}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, default=float))
        print(run.name, flush=True)


if __name__ == "__main__":
    main()
