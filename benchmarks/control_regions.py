"""Rock metrics for brain coral, the ground around it, and control scenes without brain coral.

Three comparisons, each per scene:

- **inside vs outside**, raw: rocks per km² inside the brain coral mask and
  outside it in the same image;
- **inside vs outside on matched terrain**: the outside density in each bin of
  100 m slope × local slope applied to the inside area (rockdetector.controls),
  so a difference cannot come from brain coral sitting on flatter or rougher
  ground;
- **inside vs control scenes on matched terrain**: the same, with the outside
  densities taken from HiRISE scenes at the same latitudes in which the brain
  coral classifier found none (benchmarks/control_catalog.json).

    cd /home/user/data
    python benchmarks/control_regions.py --runs runs control_runs \
        --out benchmarks/results/control_regions.json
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
from rockdetector.controls import (  # noqa: E402
    bootstrap_matched_ratio,
    matched_ratio,
    random_patch_null,
    scene_consistency,
)

SLOPE_EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 90.0])  # 100 m plane slope, degrees
LOCAL_EDGES = np.array([0, 2, 4, 6, 8, 10, 12, 15, 20, 30, 90.0])  # slope at the DTM posting
SIZES = (0.75, 1.0, 2.0)
RIDGE_M = 0.9
REGIONS = (("brain_coral", 1), ("outside", 0))
MIN_BIN_KM2 = 0.01
TILE_M = 1000.0  # spatial block for the bootstrap and the random-patch null
REPS = 1000


def bin_index(slope: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Flat 2D bin index; -1 where either value is missing."""
    # int16 keeps a 10^8-cell DTM's index near 200 MB
    i = (np.digitize(slope, SLOPE_EDGES) - 1).astype(np.int16)
    j = (np.digitize(local, LOCAL_EDGES) - 1).astype(np.int16)
    ok = np.isfinite(slope) & np.isfinite(local) & (i >= 0) & (i < len(SLOPE_EDGES) - 1) & (j >= 0)
    ok &= j < len(LOCAL_EDGES) - 1
    i *= len(LOCAL_EDGES) - 1
    i += j
    i[~ok] = -1
    return i


def tile_bin_counts(b: np.ndarray, grid: np.ndarray, code: int, tpx: int, ntc: int, nbins: int) -> np.ndarray:
    """Cells per (1 km tile, terrain bin) in one region, counted in bands of tile rows."""
    h, w = grid.shape
    ct = (np.arange(w) // tpx).astype(np.int64)
    ntiles = -(-h // tpx) * ntc
    out = np.zeros(ntiles * nbins, dtype=np.int64)
    for tr, r0 in enumerate(range(0, h, tpx)):
        bb, gg = b[r0 : r0 + tpx], grid[r0 : r0 + tpx]
        m = (gg == code) & (bb >= 0)
        idx = (tr * ntc + np.broadcast_to(ct, bb.shape)[m]) * nbins + bb[m]
        out += np.bincount(idx, minlength=ntiles * nbins)
    return out.reshape(ntiles, nbins)


def scene_tables(run: Path, tiles_dir: Path | None = None) -> dict:
    """Area and rock counts per terrain bin and region, plus summary metrics, for one scene.

    With ``tiles_dir`` the same counts are also kept per 1 km tile in
    ``<scene>.npz``, for the bootstrap and the random-patch null.
    """
    paths = json.loads((run / "paths.json").read_text())
    nbins = (len(SLOPE_EDGES) - 1) * (len(LOCAL_EDGES) - 1)
    img = np.load(paths["npy"], mmap_mode="r")
    shape = img.shape
    valid = (np.asarray(img[::16, ::16]) != 0).astype(np.uint8)
    brain = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    with rasterio.open(paths["jp2"]) as src:
        itf = src.transform
    with rasterio.open(paths["dem"]) as src:
        dem, dtf, nodata = src.read(1), src.transform, src.nodata
    maps = analysis.terrain_maps(dem, dtf, box_m=100, nodata=nodata)
    del dem
    grid = analysis.terrain_region_grid(maps, itf, shape, brain, valid)
    cell_km2 = abs(dtf.a * dtf.e) / 1e6
    b = bin_index(maps.slope_deg, maps.local_slope_deg)
    rel = maps.relative_elevation
    tpx = max(1, int(round(TILE_M / abs(dtf.a))))
    ntc = -(-grid.shape[1] // tpx)
    dem_shape = grid.shape
    tiles: dict[str, np.ndarray] = {}
    out: dict = {"area": {}, "n": {}, "metrics": {}}
    for name, code in REGIONS:
        t_area = tile_bin_counts(b, grid, code, tpx, ntc, nbins) * cell_km2
        tiles[f"area_{name}"] = t_area.astype(np.float32)
        out["area"][name] = t_area.sum(axis=0).tolist()
        r = grid == code
        out["metrics"][name] = {
            "area_km2": float(r.sum() * cell_km2),
            "ridge_km2": float((r & (rel > RIDGE_M)).sum() * cell_km2),
            "trough_km2": float((r & (rel < -RIDGE_M)).sum() * cell_km2),
            "median_slope100_deg": float(np.nanmedian(maps.slope_deg[r])) if r.any() else None,
            "median_local_slope_deg": float(np.nanmedian(maps.local_slope_deg[r])) if r.any() else None,
            "share_slope100_le_3deg": analysis.share_at_most(maps.slope_deg, grid, code, 3.0),
            "rel_elev_sd_m": float(np.nanstd(rel[r])) if r.any() else None,
        }
    del maps, grid, b, rel
    gc.collect()
    cols = ["row", "col", "diameter_m", "region", "rel_elev_m", "slope_deg", "local_slope_deg"]
    rocks = pd.read_csv(run / "analysis_100m" / "rocks_with_terrain.csv", usecols=cols)
    rb = bin_index(rocks.slope_deg.to_numpy(), rocks.local_slope_deg.to_numpy()).astype(np.int64)
    xs, ys = itf @ (rocks["col"].to_numpy() + 0.5, rocks["row"].to_numpy() + 0.5)
    dc, dr = ~dtf @ (xs, ys)
    dr, dc = np.floor(dr).astype(np.int64), np.floor(dc).astype(np.int64)
    on = (dr >= 0) & (dr < dem_shape[0]) & (dc >= 0) & (dc < dem_shape[1]) & (rb >= 0)
    rock_tile = np.where(on, (dr // tpx) * ntc + dc // tpx, -1)
    ntiles = tiles["area_outside"].shape[0]
    for name, _ in REGIONS:
        sel = (rocks.region == name).to_numpy()
        met = out["metrics"][name]
        out["n"][name] = {}
        for d in SIZES:
            s = sel & (rocks.diameter_m >= d - 1e-9).to_numpy()
            out["n"][name][str(d)] = np.bincount(rb[s & (rb >= 0)], minlength=nbins).tolist()
            k = s & (rock_tile >= 0)
            tiles[f"n_{name}_{d}"] = (
                np.bincount(rock_tile[k] * nbins + rb[k], minlength=ntiles * nbins)
                .reshape(ntiles, nbins)
                .astype(np.int32)
            )
            met[f"rocks_ge_{d}m_per_km2"] = float(s.sum() / met["area_km2"]) if met["area_km2"] > 0 else None
        big = rocks.diameter_m[sel & (rocks.diameter_m >= 0.75).to_numpy()]
        met["n_rocks_ge_0.75m"] = int(len(big))
        met["median_diameter_m"] = float(big.median()) if len(big) else None
        mid = big[(big >= 1.0) & (big <= 2.5)]
        # cumulative size-frequency slope from 1 to 2.5 m, where sizes repeat well (Methods, Repeatability)
        met["sfd_slope_1_2p5m"] = (
            float(np.log(len(big[big >= 2.5]) / len(big[big >= 1.0])) / np.log(2.5))
            if len(mid) > 50 and (big >= 2.5).sum() > 0
            else None
        )
        rel_r = rocks.rel_elev_m[sel & (rocks.diameter_m >= 0.75).to_numpy()]
        nr = int((rel_r > RIDGE_M).sum())
        nt = int((rel_r < -RIDGE_M).sum())
        met["trough_over_ridge"] = (
            float((nt / met["trough_km2"]) / (nr / met["ridge_km2"]))
            if nr and nt and met["trough_km2"] > 0.05 and met["ridge_km2"] > 0.05
            else None
        )
    if tiles_dir is not None:
        tiles_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tiles_dir / f"{run.name}.npz", tile_m=TILE_M, ncols=ntc, **tiles)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="folders of scene runs; scenes with no brain coral are controls",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", required=True, help="folder for the per-tile tables (.npz)")
    ap.add_argument("--export", help="folder for region_metrics.json/.csv and matched_ratios.csv")
    args = ap.parse_args()
    out = Path(args.out)
    tables = json.loads(out.read_text())["tables"] if out.exists() else {}
    site_of: dict[str, str] = {}
    for folder in args.runs:
        for run in sorted(p for p in Path(folder).iterdir() if (p / "paths.json").exists()):
            # the two images of a stereo pair share one DTM and cover the same ground
            site_of[run.name] = Path(json.loads((run / "paths.json").read_text())["dem"]).stem
            if run.name not in tables or not (Path(args.tiles) / f"{run.name}.npz").exists():
                tables[run.name] = scene_tables(run, Path(args.tiles))
                out.write_text(json.dumps({"tables": tables}))
                print(run.name, flush=True)
    bc = [k for k, t in tables.items() if t["metrics"]["brain_coral"]["area_km2"] > 1]
    ctrl = [k for k, t in tables.items() if t["metrics"]["brain_coral"]["area_km2"] <= 0.01]
    result: dict = {"brain_coral_scenes": bc, "control_scenes": ctrl, "scenes": {}}
    pool_n = (
        {str(d): np.sum([tables[k]["n"]["outside"][str(d)] for k in ctrl], axis=0) for d in SIZES}
        if ctrl
        else {}
    )
    pool_a = np.sum([tables[k]["area"]["outside"] for k in ctrl], axis=0) if ctrl else None
    for k, t in tables.items():
        row = {"metrics": t["metrics"], "matched": {}}
        if k in bc:
            a_in, a_out = np.array(t["area"]["brain_coral"]), np.array(t["area"]["outside"])
            for d in SIZES:
                n_in = np.array(t["n"]["brain_coral"][str(d)])
                row["matched"][f"vs_outside_ge_{d}m"] = matched_ratio(
                    n_in, a_in, np.array(t["n"]["outside"][str(d)]), a_out, MIN_BIN_KM2
                )
                if ctrl:
                    row["matched"][f"vs_controls_ge_{d}m"] = matched_ratio(
                        n_in, a_in, pool_n[str(d)], pool_a, MIN_BIN_KM2
                    )
                raw_in = n_in.sum() / max(a_in.sum(), 1e-9)
                raw_out = np.sum(t["n"]["outside"][str(d)]) / max(a_out.sum(), 1e-9)
                row["matched"][f"raw_vs_outside_ge_{d}m"] = float(raw_in / raw_out)
        result["scenes"][k] = row
    keys = sorted({m for k in bc for m in result["scenes"][k]["matched"]})
    result["across_scenes"] = {
        m: scene_consistency(
            [
                v["ratio"] if isinstance(v, dict) else v
                for v in (result["scenes"][k]["matched"].get(m) for k in bc)
                if v is not None
            ]
        )
        for m in keys
    }
    result["sites"] = {k: site_of.get(k, k) for k in tables}
    add_uncertainty(result, bc, ctrl, Path(args.tiles))
    result["across_sites"] = {m: scene_consistency(list(site_ratios(result, bc, m).values())) for m in keys}
    out.write_text(json.dumps({"tables": tables, **result}, indent=1))
    if args.export:
        export_metrics(result, Path(args.export))


def _ci(draws: np.ndarray) -> dict[str, float]:
    d = draws[np.isfinite(draws)]
    lo, med, hi = np.percentile(d, [2.5, 50, 97.5])
    return {"ci_low": float(lo), "boot_median": float(med), "ci_high": float(hi)}


def add_uncertainty(result: dict, bc: list[str], ctrl: list[str], tiles_dir: Path) -> None:
    """Tile-bootstrap intervals per scene and per site, and a random-patch null on controls."""
    draws: dict[str, dict[str, np.ndarray]] = {}
    share = []
    for k in bc:
        t = np.load(tiles_dir / f"{k}.npz")
        a_in, a_out = t["area_brain_coral"], t["area_outside"]
        share.append(a_in.sum() / (a_in.sum() + a_out.sum()))
        draws[k] = {}
        for d in SIZES:
            key = f"vs_outside_ge_{d}m"
            draws[k][key] = bootstrap_matched_ratio(
                t[f"n_brain_coral_{d}"], a_in, t[f"n_outside_{d}"], a_out, REPS, seed=0, min_area=MIN_BIN_KM2
            )
            result["scenes"][k]["matched"][key].update(_ci(draws[k][key]))
    result["site_matched"] = {}
    for d in SIZES:
        key = f"vs_outside_ge_{d}m"
        by_site: dict[str, list[np.ndarray]] = {}
        for k in bc:
            by_site.setdefault(result["sites"][k], []).append(np.log(draws[k][key]))
        for site, logs in by_site.items():
            members = [k for k in bc if result["sites"][k] == site]
            ratio = site_ratios(result, members, key)[site]
            row = result["site_matched"].setdefault(site, {"scenes": members})
            row[key] = {"ratio": ratio, **_ci(np.exp(np.mean(logs, axis=0)))}
    mean_share = float(np.mean(share)) if share else 0.3
    result["null"] = {"share": mean_share, "tile_m": TILE_M, "scenes": {}, "pooled": {}}
    pooled: dict[str, dict[str, list[np.ndarray]]] = {}
    for k in ctrl:
        t = np.load(tiles_dir / f"{k}.npz")
        area = t["area_brain_coral"] + t["area_outside"]
        row: dict = {}
        for d in SIZES:
            n = t[f"n_brain_coral_{d}"] + t[f"n_outside_{d}"]
            for kind, ncols in (("scattered", None), ("strip", int(t["ncols"]))):
                null = random_patch_null(n, area, mean_share, REPS, seed=0, min_area=MIN_BIN_KM2, ncols=ncols)
                null = null[np.isfinite(null)]
                pooled.setdefault(kind, {}).setdefault(str(d), []).append(null)
                lo, med, hi = np.percentile(null, [2.5, 50, 97.5])
                pct = {"p2.5": float(lo), "median": float(med), "p97.5": float(hi)}
                row.setdefault(kind, {})[f"ge_{d}m"] = pct
        result["null"]["scenes"][k] = row
    # Would sites drawn from no-brain-coral ground give a geometric mean this low?
    # Each fake site takes one fake-patch ratio from a control scene chosen at random.
    rng = np.random.default_rng(0)
    n_sites = len({result["sites"][k] for k in bc})
    for kind, by_d in pooled.items():
        for d, nulls in by_d.items():
            key = f"vs_outside_ge_{d}m"
            obs = np.exp(np.mean(np.log(list(site_ratios(result, bc, key).values()))))
            which = rng.integers(0, len(nulls), (20000, n_sites))
            draws = np.array([[nulls[w][rng.integers(0, len(nulls[w]))] for w in row] for row in which])
            gm = np.exp(np.log(draws).mean(axis=1))
            allv = np.concatenate(nulls)
            lo, hi = np.percentile(allv, [2.5, 97.5])
            result["null"]["pooled"].setdefault(kind, {})[f"ge_{d}m"] = {
                "p2.5": float(lo),
                "p97.5": float(hi),
                "share_below_observed_site": float(np.mean(allv <= obs)),
                "geo_mean_p": float((np.sum(gm <= obs) + 1) / (gm.size + 1)),
                "geo_mean_p2.5": float(np.percentile(gm, 2.5)),
                "geo_mean_p97.5": float(np.percentile(gm, 97.5)),
                "observed_geo_mean": float(obs),
                "n_sites": n_sites,
            }


def site_ratios(result: dict, scenes: list[str], key: str) -> dict[str, float]:
    """One ratio per site: the geometric mean over the scenes that share a DTM."""
    logs: dict[str, list[float]] = {}
    for k in scenes:
        v = result["scenes"][k]["matched"].get(key)
        r = v["ratio"] if isinstance(v, dict) else v
        if r is not None and np.isfinite(r) and r > 0:
            logs.setdefault(result["sites"][k], []).append(float(np.log(r)))
    return {site: float(np.exp(np.mean(v))) for site, v in logs.items()}


def export_metrics(result: dict, folder: Path) -> None:
    """Per-scene, per-region rock metrics as JSON and CSV for the story site."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene, row in result["scenes"].items():
        kind = "brain_coral_scene" if scene in result["brain_coral_scenes"] else "control_scene"
        for region, m in row["metrics"].items():
            if m.get("area_km2", 0) <= 0.01:
                continue
            rows.append({"scene": scene, "scene_kind": kind, "region": region, **m})
    flat = pd.json_normalize(rows, sep="_")
    flat.to_csv(folder / "region_metrics.csv", index=False)
    matched = [
        {"level": "scene", "scene": k, "site": result["sites"][k], "comparison": m}
        | (v if isinstance(v, dict) else {"ratio": v})
        for k in result["brain_coral_scenes"]
        for m, v in result["scenes"][k]["matched"].items()
    ] + [
        {"level": "site", "scene": " + ".join(row["scenes"]), "site": site, "comparison": m} | v
        for site, row in result["site_matched"].items()
        for m, v in row.items()
        if m != "scenes"
    ]
    pd.DataFrame(matched).to_csv(folder / "matched_ratios.csv", index=False)
    (folder / "region_metrics.json").write_text(
        json.dumps(
            {
                "brain_coral_scenes": result["brain_coral_scenes"],
                "control_scenes": result["control_scenes"],
                "regions": rows,
                "matched": matched,
                "sites": result["sites"],
                "across_scenes": result["across_scenes"],
                "across_sites": result["across_sites"],
                "site_matched": result["site_matched"],
                "null": result["null"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
