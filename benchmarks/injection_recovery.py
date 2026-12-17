"""Recovery of planted rocks inside and outside brain coral, scene by scene.

Is the brain coral rock deficit a detection effect? Brain coral is rougher,
and a rough background can hide shadows. This plants identical synthetic
rocks (rockdetector.injection) in 512 px crops that lie wholly inside or
wholly outside the brain coral mask, runs the survey detector (v1.3 multiscale), and
counts how many come back at each size.

    python benchmarks/injection_recovery.py --runs runs/ --out benchmarks/results/injection_recovery.json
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.analysis import mask_at  # noqa: E402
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
CROP = 512
SIZES_M = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
CROPS_PER_REGION = 10
SEP_PX = 34
H_OVER_D = 0.5
PSF_SIGMA_PX = 0.8


def pick_crops(img: np.ndarray, mask: np.ndarray, code: int, n: int, rng: np.random.Generator) -> list:
    """Top-left corners of crops whose mask cells and pixels are all ``code`` and imaged."""
    h, w = img.shape
    out: list[tuple[int, int]] = []
    for _ in range(4000):
        if len(out) >= n:
            break
        r, c = int(rng.integers(0, h - CROP)), int(rng.integers(0, w - CROP))
        rr, cc = np.meshgrid(np.linspace(r, r + CROP - 1, 5), np.linspace(c, c + CROP - 1, 5))
        if not np.all((mask_at(mask, img.shape, rr.ravel(), cc.ravel()) > 0) == bool(code)):
            continue
        if np.any(np.asarray(img[r : r + CROP : 16, c : c + CROP : 16]) == 0):
            continue
        out.append((r, c))
    return out


def run_scene(run: str, model_path: str, seed: int) -> dict:
    run_p = Path(run)
    paths = json.loads((run_p / "paths.json").read_text())
    meta = json.loads(next(run_p.glob("*/detect_meta.json")).read_text())
    geo = ImageGeometry(meta["scale_m"], meta["incidence_deg"], meta["sub_solar_azimuth_deg"])
    img = np.load(paths["npy"], mmap_mode="r")
    mask = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    model = RockClassifier.load(model_path)
    rng = np.random.default_rng(seed)
    crops = {
        name: pick_crops(img, mask, code, CROPS_PER_REGION, rng)
        for name, code in (("brain_coral", 1), ("outside", 0))
    }
    base: dict = {}
    factors = []
    for name, corners in crops.items():
        for r, c in corners:
            crop = np.ascontiguousarray(img[r : r + CROP, c : c + CROP])
            rocks = find_rocks(crop, model, geo)
            base[(name, r, c)] = (crop, rocks)
            factors.append(shadow_factor_from_rocks(crop, rocks))
    factor = float(np.nanmedian(factors))
    rows = []
    for (name, r, c), (crop, before) in base.items():
        avoid = before[["row", "col"]].to_numpy(float)
        # local roughness: standard deviation after removing the 15 px mean
        f = crop.astype(np.float32)
        rough = float(np.std(f - cv2.blur(f, (15, 15))))
        for d in SIZES_M:
            pts = plan_positions(crop.shape, 200, SEP_PX, 24, avoid, 8, rng)
            planted, truth = inject_rocks(
                crop, pts, np.full(len(pts), d), geo, H_OVER_D, factor, PSF_SIGMA_PX
            )
            after = find_rocks(planted, model, geo)
            m = match_recovered(truth, after, before, tol_px=max(3.0, 0.6 * d / geo.scale_m))
            # detections that vanished: real rocks the planted ones hid or merged with
            lost = max(0, len(before) - (len(after) - int(m.recovered.sum())))
            rows.append(
                {
                    "region": name,
                    "row": r,
                    "col": c,
                    "diameter_m": d,
                    "planted": len(m),
                    "recovered": int(m.recovered.sum()),
                    "measured_median_m": float(m.measured_m.median()) if m.recovered.any() else None,
                    "roughness_dn": rough,
                    "ground_dn": float(np.median(crop)),
                    "lost_real": lost,
                }
            )
    return {"scene": run_p.name, "shadow_factor": factor, "incidence_deg": geo.incidence_deg, "rows": rows}


def summarise(results: list[dict]) -> dict:
    out: dict = {"scenes": {}}
    for res in results:
        t = pd.DataFrame(res["rows"])
        g = t.groupby(["region", "diameter_m"]).agg(
            planted=("planted", "sum"), recovered=("recovered", "sum")
        )
        g["recovery"] = g.recovered / g.planted
        rough = t.groupby("region").roughness_dn.median()
        out["scenes"][res["scene"]] = {
            "shadow_factor": res["shadow_factor"],
            "incidence_deg": res["incidence_deg"],
            "roughness_dn": rough.to_dict(),
            "recovery": {
                reg: {str(d): float(v) for (rr, d), v in g.recovery.items() if rr == reg}
                for reg in ("brain_coral", "outside")
            },
            "measured_median_m": {
                reg: {
                    str(d): float(v)
                    for (rr, d), v in t.groupby(["region", "diameter_m"]).measured_median_m.median().items()
                    if rr == reg and v == v
                }
                for reg in ("brain_coral", "outside")
            },
        }
    return out


CORRECT_SIZES = (1.0, 1.25, 1.5)  # recovery for rocks >= 1 m, where the planted sizes are resolved


def recovery_ratio(raw: dict, reps: int = 2000, seed: int = 0) -> dict[str, float]:
    """Inside / outside recovery at 1 to 1.5 m for one scene, with a bootstrap over crops."""
    t = pd.DataFrame(raw["rows"])
    t = t[t.diameter_m.isin(CORRECT_SIZES)]
    c = t.groupby(["region", "row", "col"])[["planted", "recovered"]].sum().reset_index()
    a = c[c.region == "brain_coral"][["planted", "recovered"]].to_numpy(float)
    b = c[c.region == "outside"][["planted", "recovered"]].to_numpy(float)
    rng = np.random.default_rng(seed)
    est = (a[:, 1].sum() / a[:, 0].sum()) / (b[:, 1].sum() / b[:, 0].sum())
    draws = []
    for _ in range(reps):
        x, y = a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]
        draws.append((x[:, 1].sum() / x[:, 0].sum()) / (y[:, 1].sum() / y[:, 0].sum()))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"ratio": float(est), "ci_low": float(lo), "ci_high": float(hi), "crops": [len(a), len(b)]}


def corrected_summary(raw: list[dict], metrics: dict, exclude: tuple[str, ...] = ()) -> dict:
    """Slope-matched brain coral / outside density at >= 1 m, divided by the recovery ratio.

    One value per site (stereo pairs averaged in logs), then the across-site tests.
    """
    from rockdetector.controls import scene_consistency

    matched = {
        q["scene"]: q["ratio"]
        for q in metrics["matched"]
        if q["level"] == "scene" and q["comparison"] == "vs_outside_ge_1.0m"
    }
    rec = {r["scene"]: recovery_ratio(r) for r in raw}
    by_site: dict[str, list[tuple[float, float, float]]] = {}
    for k, r in rec.items():
        if k in exclude or k not in matched:
            continue
        m = matched[k]
        by_site.setdefault(metrics["sites"][k], []).append(
            (np.log(m), np.log(m / r["ratio"]), np.log(r["ratio"]))
        )
    logs = {s: np.mean(v, axis=0) for s, v in by_site.items()}
    sites = {
        s: {
            "matched": float(np.exp(v[0])),
            "corrected": float(np.exp(v[1])),
            "recovery_ratio": float(np.exp(v[2])),
        }
        for s, v in logs.items()
    }
    return {
        "excluded": list(exclude),
        "scenes": rec,
        "sites": sites,
        "across_sites": {
            key: scene_consistency([v[key] for v in sites.values()])
            for key in ("matched", "corrected", "recovery_ratio")
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="scene run folders, or folders of them")
    ap.add_argument("--model", default=str(ROOT / "models" / "rock_hgb.joblib"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--metrics", help="region_metrics.json from control_regions.py, to correct the deficit")
    ap.add_argument("--exclude", nargs="*", default=[], help="scenes to leave out of a second summary")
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
    done = json.loads(out.read_text()).get("raw", []) if out.exists() else []
    have = {r["scene"] for r in done}
    todo = [r for r in runs if r.name not in have]
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(run_scene, map(str, todo), [args.model] * len(todo), range(len(todo))):
            done.append(res)
            print(res["scene"], f"shadow factor {res['shadow_factor']:.2f}", flush=True)
            out.write_text(json.dumps({"raw": done, **summarise(done)}))
    result = {"raw": done, **summarise(done)}
    if args.metrics:
        metrics = json.loads(Path(args.metrics).read_text())
        result["corrected"] = corrected_summary(done, metrics)
        if args.exclude:
            result["corrected_excluding"] = corrected_summary(done, metrics, tuple(args.exclude))
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
