"""Recovery of planted rocks on ridges and in troughs, inside and outside brain coral.

The survey finds 0.70x as many rocks in brain coral troughs as on its ridges,
relative to the same contrast outside (draft_observables.py). Is that the
detector? This plants identical synthetic rocks (as injection_recovery.py) in
crops wholly inside or outside the mask, records each planted rock's height
above the 100 m plane from the DTM, and compares recovery on ridges and in
troughs (more than 0.9 m above or below the plane).

    python benchmarks/injection_by_position.py --runs runs/ \
        --out benchmarks/results/injection_by_position.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from injection_recovery import CROP, H_OVER_D, PSF_SIGMA_PX, SEP_PX, pick_crops  # noqa: E402

from rockdetector import analysis  # noqa: E402
from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.injection import (  # noqa: E402
    inject_rocks,
    match_recovered,
    plan_positions,
    shadow_factor_from_rocks,
)
from rockdetector.labels import ImageGeometry  # noqa: E402
from rockdetector.pipeline import find_rocks_multiscale as find_rocks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RIDGE_M = 0.9
SIZES_M = (1.0, 1.5, 2.0)
CROPS_PER_REGION = 12


def _side(df: pd.DataFrame) -> dict:
    n = int(len(df))
    k = int(df.recovered.sum())
    return {"planted": n, "recovered": k, "recovery": k / n if n else None}


def position_recovery(rocks: pd.DataFrame) -> dict:
    """Recovery on ridges and in troughs by region, trough ÷ ridge, and that ratio inside ÷ outside."""
    out: dict = {}
    for reg in ("brain_coral", "outside"):
        r = rocks[rocks.region == reg]
        res = {
            "ridge": _side(r[r.rel_elev_m >= RIDGE_M]),
            "trough": _side(r[r.rel_elev_m <= -RIDGE_M]),
        }
        a, b = res["trough"]["recovery"], res["ridge"]["recovery"]
        res["trough_over_ridge"] = a / b if a is not None and b else None
        out[reg] = res
    x, y = out["brain_coral"]["trough_over_ridge"], out["outside"]["trough_over_ridge"]
    out["double_ratio"] = x / y if x is not None and y else None
    return out


def run_scene(run: str, model_path: str, seed: int) -> dict:
    run_p = Path(run)
    paths = json.loads((run_p / "paths.json").read_text())
    meta = json.loads(next(run_p.glob("*/detect_meta.json")).read_text())
    geo = ImageGeometry(meta["scale_m"], meta["incidence_deg"], meta["sub_solar_azimuth_deg"])
    img = np.load(paths["npy"], mmap_mode="r")
    mask = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    with rasterio.open(paths["jp2"]) as src:
        itf = src.transform
    with rasterio.open(paths["dem"]) as src:
        maps = analysis.terrain_maps(src.read(1), src.transform, box_m=100.0, nodata=src.nodata)
    rel, rtf = maps.relative_elevation, maps.transform
    del maps
    model = RockClassifier.load(model_path)
    rng = np.random.default_rng(seed)
    rows = []
    factors = []
    crops = {
        name: pick_crops(img, mask, code, CROPS_PER_REGION, rng)
        for name, code in (("brain_coral", 1), ("outside", 0))
    }
    base = {}
    for name, corners in crops.items():
        for r, c in corners:
            crop = np.ascontiguousarray(img[r : r + CROP, c : c + CROP])
            before = find_rocks(crop, model, geo)
            base[(name, r, c)] = (crop, before)
            factors.append(shadow_factor_from_rocks(crop, before))
    factor = float(np.nanmedian(factors))
    for (name, r, c), (crop, before) in base.items():
        avoid = before[["row", "col"]].to_numpy(float)
        for d in SIZES_M:
            pts = plan_positions(crop.shape, 200, SEP_PX, 24, avoid, 8, rng)
            planted, truth = inject_rocks(
                crop, pts, np.full(len(pts), d), geo, H_OVER_D, factor, PSF_SIGMA_PX
            )
            after = find_rocks(planted, model, geo)
            m = match_recovered(truth, after, before, tol_px=max(3.0, 0.6 * d / geo.scale_m))
            elev = analysis.sample_grid(rel, rtf, itf, m.row.to_numpy() + r, m.col.to_numpy() + c)
            rows += [
                {"region": name, "diameter_m": d, "rel_elev_m": float(e), "recovered": bool(k)}
                for e, k in zip(elev, m.recovered, strict=True)
            ]
    t = pd.DataFrame(rows)
    return {
        "scene": run_p.name,
        "shadow_factor": factor,
        "crops": {k: len(v) for k, v in crops.items()},
        "all_sizes": position_recovery(t),
        "by_size": {str(d): position_recovery(t[t.diameter_m == d]) for d in SIZES_M},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "rock_hgb.joblib"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    runs = []
    for f in args.runs:
        p = Path(f)
        runs += (
            [p]
            if (p / "paths.json").exists()
            else sorted(q for q in p.iterdir() if (q / "paths.json").exists())
        )
    out = Path(args.out)
    done = json.loads(out.read_text())["scenes"] if out.exists() else []
    have = {r["scene"] for r in done}
    todo = [r for r in runs if r.name not in have]
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(run_scene, map(str, todo), [args.model] * len(todo), range(100, 100 + len(todo))):
            done.append(res)
            a = res["all_sizes"]
            print(res["scene"], "double ratio", a["double_ratio"], flush=True)
            out.write_text(json.dumps({"scenes": done}, indent=1))


if __name__ == "__main__":
    main()
