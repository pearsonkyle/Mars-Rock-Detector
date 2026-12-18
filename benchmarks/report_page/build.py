"""Build the data files for the interactive multi-scene report.

For every finished scene in ``--runs`` (written by run_scenes.py) this
writes ``<out>/data/<observation>.json`` with map images, rock positions
and charts, and ``<out>/data/scenes.json`` with the cross-scene summary.
``template.html`` is copied to ``<out>/index.html``.

    python benchmarks/report_page/build.py --runs runs/ --training training/ --out site/
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**40))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage, stats  # noqa: E402
from skimage import measure  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from rockdetector import analysis  # noqa: E402
from rockdetector.labels import ImageGeometry, label_float, parse_pds3_label  # noqa: E402

HERO = 1024
REL_STOPS = np.array([[24, 66, 140], [86, 150, 200], [240, 238, 230], [240, 150, 60], [180, 40, 20]], float)
HEAT_STOPS = np.array([[255, 245, 200], [253, 190, 90], [235, 100, 40], [170, 20, 40], [80, 0, 60]], float)
SLOPE_STOPS = np.array([[10, 10, 30], [70, 20, 110], [180, 50, 100], [245, 130, 60], [252, 240, 170]], float)


def ramp(t: np.ndarray, stops: np.ndarray) -> np.ndarray:
    t = np.clip(np.nan_to_num(t), 0, 1)
    x = t * (len(stops) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def webp(arr: np.ndarray, q: int = 82) -> str:
    if arr.ndim == 2:
        mode = "L"
    else:
        mode = "RGB" if arr.shape[2] == 3 else "RGBA"
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode).save(buf, "WEBP", quality=q, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def contour_paths(mask: np.ndarray, scale: float, min_len: int = 4) -> list[str]:
    out = []
    for cp in measure.find_contours(np.pad(mask.astype(float), 1), 0.5):
        if len(cp) < min_len:
            continue
        out.append("M" + "L".join(f"{(p[1] - 1) * scale:.1f},{(p[0] - 1) * scale:.1f}" for p in cp) + "Z")
    return out


def old_ensemble(training: Path):
    from validate_scene import old_detector

    tr = pd.read_csv(training / "training_data_121.csv")
    x = tr.drop(columns="label").to_numpy(np.float32)
    y = tr["label"].to_numpy().astype(int)
    return old_detector(x, y, 0)


def ratio(enr: pd.DataFrame, region: str) -> float:
    e = enr[enr.region == region]
    low = e[e.bin_hi_m <= -0.9]
    mid = e[(e.bin_lo_m >= -0.3) & (e.bin_hi_m <= 0.3)]
    high = e[e.bin_lo_m >= 0.9]

    def dens(a):
        area = a.terrain_km2.sum()
        return a.n_rocks.sum() / area if area > 0 else np.nan

    return dens(low) / dens(mid), dens(high) / dens(mid)


def above_share(enr: pd.DataFrame, region: str) -> float:
    """Fraction of a region's rocks that sit above the local plane."""
    e = enr[enr.region == region]
    total = e.n_rocks.sum()
    return float(e[e.bin_lo_m >= 0].n_rocks.sum() / total) if total else np.nan


MIN_KM2 = 0.05  # terrain area a bin needs in each region before its ratio is shown
MIN_ROCKS = 100  # rocks a bin needs in each region before its ratio is shown


def ratio_curve(table: pd.DataFrame, lo: str, hi: str) -> list[list[float]]:
    """Inside ÷ outside rock density per bin, where both regions have enough terrain and rocks."""
    p = table.pivot_table(
        index=[lo, hi], columns="region", values=["density_per_km2", "terrain_km2", "n_rocks"]
    )
    pts = []
    for (a, b), r in p.iterrows():
        ok = all(
            r[("terrain_km2", g)] >= MIN_KM2 and r[("n_rocks", g)] >= MIN_ROCKS for g in analysis.REGIONS
        )
        if ok:
            pts.append(
                [(a + b) / 2, r[("density_per_km2", "brain_coral")] / r[("density_per_km2", "outside")]]
            )
    return pts


def size_shape(sfd: pd.DataFrame) -> list[list[float]]:
    """Inside ÷ outside share of rocks in each size bin: 1 everywhere means the same size distribution."""
    out = []
    tot = sfd.groupby("region").n.sum()
    p = sfd.assign(d=sfd.d_lo_m.round(2)).pivot_table(index="d", columns="region", values="n", aggfunc="sum")
    for d, r in p.iterrows():
        if min(r.get("brain_coral", 0), r.get("outside", 0)) >= MIN_ROCKS:
            share = {g: r[g] / tot[g] for g in analysis.REGIONS}
            out.append([d + 0.125, share["brain_coral"] / share["outside"]])
    return out


def contrast(run: Path, min_d: float, rng: np.random.Generator) -> dict:
    """Curves and tests that compare brain coral with the terrain around it in one scene."""
    a = run / "analysis_100m"
    out: dict = {
        "rel": ratio_curve(pd.read_csv(a / "elevation_enrichment.csv"), "bin_lo_m", "bin_hi_m"),
        "size": size_shape(pd.read_csv(a / "size_frequency.csv")),
    }
    for name, f in (("lslope", "local_slope_enrichment.csv"), ("pslope", "slope_enrichment.csv")):
        if (a / f).exists():
            out[name] = ratio_curve(pd.read_csv(a / f), "bin_lo_deg", "bin_hi_deg")
    cols = ["region", "diameter_m", "height_m", "local_slope_deg"]
    r = pd.read_csv(a / "rocks_with_terrain.csv", usecols=lambda c: c in cols)
    r = r[r.diameter_m >= min_d]
    tests = {}
    for key, values in (("diameter", r.diameter_m), ("aspect", r.height_m / r.diameter_m)):
        g = {k: values[r.region == k].dropna().to_numpy() for k in analysis.REGIONS}
        if min(len(v) for v in g.values()) < 50:
            continue
        sub = {k: rng.choice(v, min(len(v), 200_000), replace=False) for k, v in g.items()}
        ks = stats.ks_2samp(sub["brain_coral"], sub["outside"])
        tests[key] = {
            "median_bc": float(np.median(g["brain_coral"])),
            "median_out": float(np.median(g["outside"])),
            "ks": float(ks.statistic),
        }
    if "local_slope_deg" in r:
        g = {k: r.local_slope_deg[r.region == k].dropna().to_numpy() for k in analysis.REGIONS}
        if min(len(v) for v in g.values()) >= 50:
            tests["rock_slope"] = {
                "median_bc": float(np.median(g["brain_coral"])),
                "median_out": float(np.median(g["outside"])),
            }
    out["tests"] = tests
    return out


def build_scene(obs: str, run: Path, ens, out: Path) -> dict:
    paths = json.loads((run / "paths.json").read_text())
    img = np.load(paths["npy"], mmap_mode="r")
    h, w = img.shape
    geo = ImageGeometry.from_labels(paths["label"], paths["rdr"])
    lab = parse_pds3_label(Path(paths["label"]).read_text(errors="replace"))
    lat = 0.5 * (label_float(lab, "MINIMUM_LATITUDE") + label_float(lab, "MAXIMUM_LATITUDE"))
    lon = label_float(lab, "CENTER_LONGITUDE")
    brain = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    a100 = run / "analysis_100m"
    rocks = pd.read_csv(a100 / "rocks_with_terrain.csv")
    summ = pd.read_csv(a100 / "region_summary.csv")
    sfd = pd.read_csv(a100 / "size_frequency.csv")
    enr = pd.read_csv(a100 / "elevation_enrichment.csv")
    enr20 = pd.read_csv(run / "analysis_20m" / "elevation_enrichment.csv")
    meta = json.loads(next(run.glob("*/detect_meta.json")).read_text())
    min_d = float(summ.min_diameter_m.iloc[0])
    big = rocks[rocks.diameter_m >= min_d]
    with rasterio.open(paths["jp2"]) as s:
        itf = s.transform
    with rasterio.open(paths["dem"]) as s:
        dem = s.read(1).astype(np.float64)
        dtf = s.transform
        nod = s.nodata
    if nod is not None:
        dem[dem == nod] = np.nan
    dem[dem < -1e6] = np.nan
    maps = analysis.terrain_maps(dem, dtf, box_m=100)

    d: dict = {"obs": obs, "lat": lat, "lon": lon, "scale_m": geo.scale_m, "incidence": geo.incidence_deg}
    d["azimuth"] = geo.sub_solar_azimuth_deg
    d["shape"] = [h, w]
    d["seconds"] = meta["seconds_detect"]
    d["n_rocks"] = len(rocks)
    d["min_d"] = min_d

    # ---- overview ----
    step = int(math.ceil(max(h, w) / 1100))
    small = np.asarray(img[::step, ::step]).astype(np.float32)
    valid = small > 0
    oh, ow = small.shape
    rr, cc = np.mgrid[0:oh, 0:ow]
    xs, ys = itf @ (cc * step + step / 2, rr * step + step / 2)
    dc, dr = ~dtf @ (xs, ys)
    inside = (dr >= 0) & (dr < dem.shape[0]) & (dc >= 0) & (dc < dem.shape[1])
    dr = np.clip(dr.astype(int), 0, dem.shape[0] - 1)
    dc = np.clip(dc.astype(int), 0, dem.shape[1] - 1)
    fill = np.nanmean(dem)
    dem_s = ndimage.gaussian_filter(np.where(np.isfinite(dem), dem, fill), 2)
    gy, gx = np.gradient(dem_s)
    az, alt = np.radians(315), np.radians(40)
    sl = np.arctan(np.hypot(gx, gy))
    asp = np.arctan2(-gx, gy)
    hs = (np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp))[dr, dc]
    elev = np.where(inside, dem[dr, dc], np.nan)
    e_lo, e_hi = np.nanpercentile(elev, 2), np.nanpercentile(elev, 98)
    e = np.clip(np.nan_to_num((elev - e_lo) / max(e_hi - e_lo, 1e-6)), 0, 1)
    tint = np.array([70, 52, 44]) * (1 - e[..., None]) + np.array([226, 200, 168]) * e[..., None]
    relief = np.clip(tint * np.clip(0.55 + 0.6 * (hs[..., None] - 0.5), 0.2, 1.2), 0, 255)
    alpha = np.where(valid & inside, 255, 0)
    d["ov"] = {"w": ow, "h": oh, "step": step, "m_per_px": step * geo.scale_m, "elev": [e_lo, e_hi]}
    d["ov"]["relief"] = webp(np.dstack([relief, alpha]))
    d["ov"]["photo"] = webp(np.dstack([small, small, small, np.where(valid, 255, 0)]))
    cnt = np.zeros((oh, ow))
    np.add.at(
        cnt,
        (
            np.clip((big.row // step).astype(int), 0, oh - 1),
            np.clip((big.col // step).astype(int), 0, ow - 1),
        ),
        1,
    )
    k = max(3, int(round(100 / (step * geo.scale_m))) | 1)
    num = ndimage.uniform_filter(cnt, k)
    den = ndimage.uniform_filter(valid.astype(float), k)
    dens = np.where(
        (den > 0.5) & valid, num / np.maximum(den, 1e-9) / ((step * geo.scale_m) ** 2 / 1e6), np.nan
    )
    lo, hi = np.nanpercentile(dens, 5), np.nanpercentile(dens, 98)
    heat = ramp((dens - lo) / max(hi - lo, 1e-9), HEAT_STOPS)
    d["ov"]["heat"] = webp(np.dstack([heat, np.where(np.isfinite(dens), 255, 0)]))
    d["ov"]["heat_range"] = [lo, hi]
    bm = analysis.resample_mask(brain, (oh, ow)) * valid
    d["ov"]["brain"] = contour_paths(bm, 1.0, 8)

    # ---- hero crop inside the brain coral, where its ridges and troughs are strongest ----
    mh, mw = brain.shape
    best = None
    for r in range(0, h - HERO, 256):
        for c in range(0, w - HERO, 256):
            cells = brain[r * mh // h : (r + HERO) * mh // h + 1, c * mw // w : (c + HERO) * mw // w + 1]
            frac = round(float(cells.mean()), 1)
            if frac < 0.8:
                continue
            if (np.asarray(img[r : r + HERO : 32, c : c + HERO : 32]) == 0).any():
                continue
            # relief inside the crop, sampled on a coarse grid of DEM cells
            # brain coral ridges repeat every ~10-20 m: score the crop by DEM relief
            # left after removing a 5-sample (~20 m) running mean
            gr, gc = np.mgrid[0:64, 0:64]
            xs, ys = itf @ (c + gc * HERO / 64, r + gr * HERO / 64)
            dc, dr = ~dtf @ (xs, ys)
            dr = np.clip(np.floor(dr).astype(int), 0, dem.shape[0] - 1)
            dc = np.clip(np.floor(dc).astype(int), 0, dem.shape[1] - 1)
            rel = maps.relative_elevation[dr, dc]
            if np.isnan(rel).mean() > 0.02:
                continue
            rel = np.nan_to_num(rel, nan=float(np.nanmean(rel)))
            short = rel - ndimage.uniform_filter(rel, 5, mode="nearest")
            score = (frac, float(short[4:-4, 4:-4].std()))
            if best is None or score > best[0]:
                best = (score, r, c)
    if best is None:
        best = (0, h // 2 - HERO // 2, w // 2 - HERO // 2)
    _, r0, c0 = best
    crop = np.asarray(img[r0 : r0 + HERO, c0 : c0 + HERO])
    hero: dict = {"row": r0, "col": c0, "size": HERO, "m_per_px": geo.scale_m}
    hero["photo"] = webp(crop, 88)
    hero["dn"] = [int(crop.min()), int(np.percentile(crop, 50)), int(crop.max())]
    g = HERO // 4
    gr, gc = np.mgrid[0:g, 0:g]
    xs, ys = itf @ (c0 + gc * 4 + 2, r0 + gr * 4 + 2)
    dc, dr = ~dtf @ (xs, ys)
    dr = np.clip(np.floor(dr).astype(int), 0, dem.shape[0] - 1)
    dc = np.clip(np.floor(dc).astype(int), 0, dem.shape[1] - 1)
    rel = maps.relative_elevation[dr, dc]
    slope = maps.local_slope_deg[dr, dc]
    hero["rel"] = webp(np.dstack([ramp((rel + 2) / 4, REL_STOPS), np.where(np.isfinite(rel), 255, 0)]))
    smax = float(np.nanpercentile(slope, 98)) if np.isfinite(slope).any() else 10.0
    smax = max(2.0, math.ceil(smax))
    hero["slope"] = webp(np.dstack([ramp(slope / smax, SLOPE_STOPS), np.where(np.isfinite(slope), 255, 0)]))
    hero["slope_max"] = smax
    hb = np.array(
        [
            [
                analysis.mask_at(brain, (h, w), np.array([r0 + y]), np.array([c0 + x]))[0]
                for x in range(0, HERO, 8)
            ]
            for y in range(0, HERO, 8)
        ],
        float,
    )
    hero["brain"] = [
        "M" + "L".join(f"{p[1] * 8:.0f},{p[0] * 8:.0f}" for p in cp)
        for cp in measure.find_contours(hb, 0.5)
        if len(cp) > 3
    ]
    sel = rocks[(rocks.row >= r0) & (rocks.row < r0 + HERO) & (rocks.col >= c0) & (rocks.col < c0 + HERO)]
    hero["rocks"] = [
        [
            round(r.col - c0, 1),
            round(r.row - r0, 1),
            round(r.diameter_m, 2),
            None if not np.isfinite(r.rel_elev_m) else round(r.rel_elev_m, 2),
            int(r.region == "brain_coral"),
            None if not np.isfinite(r.height_m) else round(r.height_m, 2),
        ]
        for r in sel.itertuples()
    ]
    from validate_scene import run_old

    old_df, old_s = run_old(ens, crop.astype(np.float32))
    hero["old"] = [[round(r.col, 1), round(r.row, 1)] for r in old_df.itertuples()]
    hero["seams"] = [[(512 - (c0 % 512)) % 512, (512 - (r0 % 512)) % 512]]
    d["hero"] = hero

    # ---- charts ----
    d["summary"] = summ.to_dict("records")
    d["sfd"] = sfd.to_dict("records")
    d["enrich"] = enr.to_dict("records")
    d["enrich20"] = enr20.to_dict("records")
    hd = []
    bins = np.arange(min_d, 4.01, 0.25)
    for region in analysis.REGIONS:
        s = rocks[(rocks.region == region) & (rocks.diameter_m >= min_d)]
        idx = np.digitize(s.diameter_m, bins) - 1
        for i in range(len(bins) - 1):
            v = s.height_m[idx == i].dropna()
            if len(v) >= 20:
                hd.append(
                    {
                        "region": region,
                        "d": (bins[i] + bins[i + 1]) / 2,
                        "h50": v.median(),
                        "h25": v.quantile(0.25),
                        "h75": v.quantile(0.75),
                        "n": len(v),
                    }
                )
    d["height_diam"] = hd
    lr = {reg: ratio(enr, reg) for reg in analysis.REGIONS}
    d["low_ratio"] = {k: v[0] for k, v in lr.items()}
    d["high_ratio"] = {k: v[1] for k, v in lr.items()}
    d["above_share"] = {reg: above_share(enr, reg) for reg in analysis.REGIONS}
    d = clean(d)
    (out / "data" / f"{obs}.json").write_text(json.dumps(d, allow_nan=False, separators=(",", ":")))
    row = {
        k: d[k]
        for k in (
            "obs",
            "lat",
            "lon",
            "scale_m",
            "incidence",
            "azimuth",
            "seconds",
            "n_rocks",
            "min_d",
            "low_ratio",
            "high_ratio",
            "above_share",
        )
    }
    row["summary"] = d["summary"]
    row["shape"] = d["shape"]
    row["old_hero_blobs"] = len(hero["old"])
    row["new_hero_rocks"] = len(hero["rocks"])
    row["old_hero_seconds"] = old_s
    return row, sfd, enr


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PARTS = {
    "<!--ANALYZE-->": "analyze.html",
    "<!--LABEL-->": "label.html",
    "<!--METHODS-->": "methods.html",
    "<!--METHODS2-->": "methods2.html",
}
SCRIPTS = ("analyze.js", "analyze-worker.js", "label.js", "bigrock.js", "methods.js")
RESULTS = (
    "train_all",
    "learning_curve",
    "repeat_pairs",
    "draft_observables",
    "preprocess_compare",
    "window_compare",
)
EXAMPLES = ("PSP_001410_2210", "ESP_046707_2220")
EXAMPLE_SIZE = 1024


def assemble_site(out: Path, runs: Path, label_dir: Path) -> None:
    """Write index.html from the template and its tab parts, and copy the scripts, model and results."""
    html = (HERE / "template.html").read_text()
    for marker, part in PARTS.items():
        html = html.replace(marker, (HERE / part).read_text())
    (out / "index.html").write_text(html)
    for name in SCRIPTS:
        shutil.copy(HERE / name, out / name)
    shutil.copy(REPO / "web" / "detector.js", out / "detector.js")
    shutil.copy(REPO / "web" / "model.json", out / "model.json")
    (out / "data" / "results").mkdir(parents=True, exist_ok=True)
    for name in RESULTS:
        src = REPO / "benchmarks" / "results" / f"{name}.json"
        if src.exists():
            shutil.copy(src, out / "data" / "results" / f"{name}.json")
    if label_dir.exists():
        shutil.copytree(label_dir, out / "label", dirs_exist_ok=True)
        write_examples(out, runs, json.loads((label_dir / "tiles.json").read_text()))


def write_examples(out: Path, runs: Path, tiles: dict) -> None:
    """A 1024 px crop inside brain coral for each example scene, centred on one of its labelling tiles."""
    (out / "examples").mkdir(exist_ok=True)
    for obs in EXAMPLES:
        tile = next((t for t in tiles["tiles"] if t["scene"] == obs and t["inside"]), None)
        paths_file = runs / obs / "paths.json"
        if tile is None or not paths_file.exists():
            continue
        paths = json.loads(paths_file.read_text())
        npy = Path(paths["npy"])
        img = np.load(npy if npy.is_absolute() else runs.parent / npy, mmap_mode="r")
        half = EXAMPLE_SIZE // 2
        r = int(np.clip(tile["row"] + tiles["size"] // 2 - half, 0, img.shape[0] - EXAMPLE_SIZE))
        c = int(np.clip(tile["col"] + tiles["size"] // 2 - half, 0, img.shape[1] - EXAMPLE_SIZE))
        cv2.imwrite(
            str(out / "examples" / f"{obs}.png"), np.asarray(img[r : r + EXAMPLE_SIZE, c : c + EXAMPLE_SIZE])
        )
        meta = {
            "name": f"{obs} ({EXAMPLE_SIZE} px crop at row {r}, col {c})",
            "image": f"examples/{obs}.png",
            "scale_m": tile["scale_m"],
            "incidence_deg": tile["incidence_deg"],
            "sub_solar_azimuth_deg": tile["sub_solar_azimuth_deg"],
        }
        (out / "examples" / f"{obs}.json").write_text(json.dumps(meta))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--training", required=True)
    ap.add_argument("--validation")
    ap.add_argument("--patch")
    ap.add_argument("--controls", help="region_metrics.json from benchmarks/control_regions.py --export")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--old-sorting", help="per-image rock-position table from the old detector outputs")
    ap.add_argument(
        "--label-dir", default=str(REPO / "site" / "label"), help="tiles from benchmarks/label_tiles.py"
    )
    ap.add_argument("--site-only", action="store_true", help="rebuild the page, scripts and examples only")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    assemble_site(out, Path(args.runs), Path(args.label_dir))
    if args.site_only:
        return
    ens = None
    cache = out / "data" / "_rows.json"
    rows = json.loads(cache.read_text()) if cache.exists() else {}
    all_sfd, all_enr, all_slope = [], [], []
    for run in sorted(Path(args.runs).iterdir()):
        if not (run / "analysis_20m" / "region_summary.csv").exists():
            continue
        obs = run.name
        if obs not in rows or (args.only and obs in args.only) or not (out / "data" / f"{obs}.json").exists():
            ens = ens or old_ensemble(Path(args.training))
            print("building", obs, flush=True)
            rows[obs], _, _ = build_scene(obs, run, ens, out)
            cache.write_text(json.dumps(rows))
        sfd = pd.read_csv(run / "analysis_100m" / "size_frequency.csv")
        sfd["obs"] = obs
        # each scene's bins start at its own 3 px limit; snap them to one grid
        sfd["d_lo_m"] = sfd["d_lo_m"].round(2)
        all_sfd.append(sfd)
        e = pd.read_csv(run / "analysis_100m" / "elevation_enrichment.csv")
        e["obs"] = obs
        all_enr.append(e)
        rows[obs]["contrast"] = contrast(run, rows[obs]["min_d"], np.random.default_rng(0))
        ls = run / "analysis_100m" / "local_slope_enrichment.csv"
        if ls.exists():
            all_slope.append(pd.read_csv(ls))
    combined: dict = {"scenes": sorted(rows.values(), key=lambda r: r["obs"])}
    if all_sfd:
        s = pd.concat(all_sfd)
        areas = {(r["obs"], q["region"]): q["area_km2"] for r in combined["scenes"] for q in r["summary"]}
        s["area"] = [areas.get((o, g), np.nan) for o, g in zip(s.obs, s.region)]
        tot = s.groupby(["region", "d_lo_m"]).agg(n=("n", "sum")).reset_index()
        area_tot = {g: sum(v for (o, gg), v in areas.items() if gg == g) for g in analysis.REGIONS}
        tot["n_per_km2"] = tot.n / tot.region.map(area_tot)
        tot = tot.sort_values(["region", "d_lo_m"])
        tot["cum_n_per_km2"] = tot.groupby("region")["n"].transform(
            lambda x: x[::-1].cumsum()[::-1]
        ) / tot.region.map(area_tot)
        combined["sfd"] = tot.to_dict("records")
        combined["area_km2"] = area_tot
        en = (
            pd.concat(all_enr)
            .groupby(["region", "bin_lo_m", "bin_hi_m"])
            .agg(n_rocks=("n_rocks", "sum"), terrain_km2=("terrain_km2", "sum"))
            .reset_index()
        )
        en["density_per_km2"] = en.n_rocks / en.terrain_km2.where(en.terrain_km2 > 0)
        en["density_err"] = np.sqrt(en.n_rocks) / en.terrain_km2.where(en.terrain_km2 > 0)
        combined["enrich"] = en.to_dict("records")
        pooled = {"rel": ratio_curve(en, "bin_lo_m", "bin_hi_m")}
        if all_slope:
            sl = (
                pd.concat(all_slope)
                .groupby(["region", "bin_lo_deg", "bin_hi_deg"])
                .agg(n_rocks=("n_rocks", "sum"), terrain_km2=("terrain_km2", "sum"))
                .reset_index()
            )
            sl["density_per_km2"] = sl.n_rocks / sl.terrain_km2.where(sl.terrain_km2 > 0)
            pooled["lslope"] = ratio_curve(sl, "bin_lo_deg", "bin_hi_deg")
        pooled["size"] = size_shape(tot)
        combined["pooled_contrast"] = pooled
    if args.old_sorting and Path(args.old_sorting).exists():
        old = pd.read_csv(args.old_sorting).set_index("image")
        combined["old_sorting"] = {
            k: {"bc_high": v.bc_high, "bg_high": v.bg_high, "bc_med": v.bc_med, "bg_med": v.bg_med}
            for k, v in old.iterrows()
        }
    if args.validation and Path(args.validation).exists():
        combined["validation"] = json.loads(Path(args.validation).read_text())
    if args.controls and Path(args.controls).exists():
        combined["controls"] = json.loads(Path(args.controls).read_text())
    if args.patch and Path(args.patch).exists():
        combined["patch"] = json.loads(Path(args.patch).read_text())
    (out / "data" / "scenes.json").write_text(
        json.dumps(clean(combined), allow_nan=False, separators=(",", ":"))
    )
    print("scenes:", len(combined["scenes"]))


if __name__ == "__main__":
    main()
