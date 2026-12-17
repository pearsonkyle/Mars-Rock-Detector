"""Draw big-rock candidates (1.75 m and up) for labelling on the site's Label tab.

The full-resolution classifier sees an 11 px window, so rocks wider than about
7 px are missed or measured small. Half- and quarter-resolution passes find
them, but also call the shading of brain coral troughs boulders. These
candidates, from every pass, become the labels that train a coarse-scale
classifier.

For each brain coral scene, random 1024 px crops inside and outside the mask
are run through ``find_rocks_pyramid``; candidates are drawn evenly from each
level (and from full-resolution detections of 1.5 m and up), and a 160 px
image chip is saved around each one.

    python benchmarks/big_rock_candidates.py --runs runs/ --out site/label/big
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.analysis import mask_at  # noqa: E402
from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.labels import ImageGeometry  # noqa: E402
from rockdetector.pipeline import find_rocks_pyramid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CROP = 1024
CHIP = 160  # pixels; 40 m at 0.25 m/px
CROPS_PER_REGION = 2
PER_SCENE = {1: 4, 2: 6, 4: 6}  # candidates per pass level
MIN_D_M = {1: 1.5, 2: 1.75, 4: 1.75}


def pick_crops(img: np.ndarray, mask: np.ndarray, inside: bool, n: int, rng: np.random.Generator) -> list:
    h, w = img.shape
    out: list[tuple[int, int]] = []
    for _ in range(3000):
        if len(out) >= n:
            break
        r, c = int(rng.integers(0, h - CROP)), int(rng.integers(0, w - CROP))
        rr, cc = np.meshgrid(np.linspace(r, r + CROP - 1, 5), np.linspace(c, c + CROP - 1, 5))
        if not np.all((mask_at(mask, img.shape, rr.ravel(), cc.ravel()) > 0) == inside):
            continue
        if np.any(np.asarray(img[r : r + CROP : 16, c : c + CROP : 16]) == 0):
            continue
        out.append((r, c))
    return out


def scene_candidates(run: Path, model: RockClassifier, rng: np.random.Generator) -> list[dict]:
    paths = json.loads((run / "paths.json").read_text())
    meta = json.loads(next(run.glob("*/detect_meta.json")).read_text())
    geo = ImageGeometry(meta["scale_m"], meta["incidence_deg"], meta["sub_solar_azimuth_deg"])
    img = np.load(paths["npy"], mmap_mode="r")
    mask = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    found = []
    for inside in (True, False):
        for r0, c0 in pick_crops(img, mask, inside, CROPS_PER_REGION, rng):
            crop = np.ascontiguousarray(img[r0 : r0 + CROP, c0 : c0 + CROP])
            df = find_rocks_pyramid(crop, model, geo)
            df = df.assign(row=df.row + r0, col=df.col + c0, inside=inside)
            found.append(df)
    if not found:
        return []
    allc = pd.concat(found, ignore_index=True)
    half = CHIP // 2
    h, w = img.shape
    ok = (allc.row > half) & (allc.row < h - half) & (allc.col > half) & (allc.col < w - half)
    allc = allc[ok]
    out = []
    for level, n in PER_SCENE.items():
        pool = allc[(allc.level == level) & (allc.diameter_m >= MIN_D_M[level])]
        if pool.empty:
            continue
        # half inside, half outside where possible
        take = []
        for ins in (True, False):
            sub = pool[pool.inside == ins]
            k = min(len(sub), n // 2)
            take.append(sub.sample(k, random_state=int(rng.integers(1 << 31))) if k else sub.iloc[:0])
        picked = pd.concat(take)
        if len(picked) < n:
            rest = pool.drop(picked.index)
            picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)), random_state=0)])
        for _, q in picked.iterrows():
            out.append(
                {
                    "scene": run.name,
                    "row": float(q.row),
                    "col": float(q.col),
                    "diameter_m": float(q.diameter_m),
                    "level": int(level),
                    "inside": bool(q.inside),
                    "prob": float(q.prob),
                    "scale_m": geo.scale_m,
                    "incidence_deg": geo.incidence_deg,
                    "sub_solar_azimuth_deg": geo.sub_solar_azimuth_deg,
                }
            )
    for c in out:
        r, cc = int(round(c["row"])), int(round(c["col"]))
        c["id"] = f"{c['scene']}_{r}_{cc}"
        c["chip_row"], c["chip_col"] = r - half, cc - half
        chip = np.asarray(img[r - half : r + half, cc - half : cc + half])
        c["_chip"] = chip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "rock_hgb.joblib"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "chips").mkdir(parents=True, exist_ok=True)
    model = RockClassifier.load(args.model)
    rng = np.random.default_rng(args.seed)
    cands = []
    for folder in args.runs:
        for run in sorted(p for p in Path(folder).iterdir() if (p / "paths.json").exists()):
            mask = json.loads((run / "paths.json").read_text())["mask"]
            if not Path(mask).exists() or cv2.imread(mask, cv2.IMREAD_GRAYSCALE).max() == 0:
                continue
            got = scene_candidates(run, model, rng)
            for c in got:
                cv2.imwrite(str(out / "chips" / f"{c['id']}.png"), c.pop("_chip"))
            cands += got
            print(run.name, len(got), flush=True)
    order = rng.permutation(len(cands))
    meta = {"chip_px": CHIP, "candidates": [cands[i] for i in order]}
    (out / "candidates.json").write_text(json.dumps(meta, indent=1))
    print("total", len(cands))


if __name__ == "__main__":
    main()
