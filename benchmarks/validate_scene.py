"""Validate the old and new detectors on crops of a real HiRISE scene.

Measures, for each detector, on 1024x1024 crops inside and outside the
brain coral mask: run time, rock count, stability when the model is
retrained on a different 90% of the labels with a different seed, sensitivity to a change of image gain
and offset, and agreement between the two detectors. Writes a JSON
summary used by the report figures.

    python benchmarks/validate_scene.py --image scene.npy --label ORTHO.LBL \
        --sun-label RDR.LBL --brain-mask mask.png --training training/ --out val.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.labels import ImageGeometry  # noqa: E402
from rockdetector.pipeline import find_rocks  # noqa: E402
from trainer import Ensembler  # noqa: E402

CROP = 1024


def old_detector(x: np.ndarray, y: np.ndarray, seed: int) -> Ensembler:
    models = [
        RandomForestClassifier(class_weight="balanced", random_state=seed * 100 + i, n_jobs=-1)
        for i in range(9)
    ]
    ens = Ensembler(models)
    ens.fit(x, y)
    return ens


def run_old(ens: Ensembler, img: np.ndarray) -> tuple[pd.DataFrame, float]:
    """The original eval_rock.py logic (prob > 0.6, drop blobs <= 2 px), without seams."""
    t0 = time.time()
    big = np.pad(img, 5, mode="reflect")
    win = sliding_window_view(big, (11, 11))
    prob = np.zeros(img.shape, np.float32)
    for r in range(0, img.shape[0], 128):
        p = win[r : r + 128].reshape(-1, 121)
        prob[r : r + 128] = ens.predict(p, prob=True)[0][:, 1].reshape(-1, img.shape[1])
    mask = prob > 0.6
    lab, n = ndimage.label(mask)
    ids = np.arange(1, n + 1)
    area = ndimage.sum(mask, lab, ids)
    keep = ids[area > 2]
    com = np.array(ndimage.center_of_mass(mask, lab, keep)).reshape(-1, 2)
    dt = time.time() - t0
    return pd.DataFrame({"row": com[:, 0], "col": com[:, 1], "area_px": area[area > 2]}), dt


def run_new(model: RockClassifier, img: np.ndarray, geo: ImageGeometry) -> tuple[pd.DataFrame, float]:
    t0 = time.time()
    df = find_rocks(img, model, geo, tile=1024)
    return df, time.time() - t0


def match_fraction(a: pd.DataFrame, b: pd.DataFrame, radius: float = 3.0) -> float:
    """Share of rocks in ``a`` with a rock of ``b`` within ``radius`` pixels."""
    if len(a) == 0:
        return float("nan")
    if len(b) == 0:
        return 0.0
    d, _ = cKDTree(b[["row", "col"]].to_numpy()).query(a[["row", "col"]].to_numpy())
    return float(np.mean(d <= radius))


def pick_crops(img: np.ndarray, brain: np.ndarray, n_each: int, seed: int = 0) -> list[tuple[str, int, int]]:
    rng = np.random.default_rng(seed)
    h, w = img.shape
    mh, mw = brain.shape
    out: list[tuple[str, int, int]] = []
    want = {"brain_coral": n_each, "outside": n_each}
    tries = 0
    while any(want.values()) and tries < 5000:
        tries += 1
        r = int(rng.integers(0, h - CROP))
        c = int(rng.integers(0, w - CROP))
        cells = brain[r * mh // h : (r + CROP) * mh // h + 1, c * mw // w : (c + CROP) * mw // w + 1]
        region = "brain_coral" if cells.all() else "outside" if not cells.any() else None
        if region is None or want[region] == 0:
            continue
        if (np.asarray(img[r : r + CROP, c : c + CROP]) == 0).any():
            continue
        out.append((region, r, c))
        want[region] -= 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--sun-label", required=True)
    ap.add_argument("--brain-mask", required=True)
    ap.add_argument("--training", default="training/")
    ap.add_argument("--crops", type=int, default=2, help="crops per region")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="validation.json")
    args = ap.parse_args()

    img = np.load(args.image, mmap_mode="r") if args.image.endswith(".npy") else None
    if img is None:
        import glymur

        img = glymur.Jp2k(args.image)[:]
    brain = cv2.imread(args.brain_mask, cv2.IMREAD_GRAYSCALE) > 0
    geo = ImageGeometry.from_labels(args.label, args.sun_label)
    tr = pd.read_csv(Path(args.training) / "training_data_121.csv")
    x = tr.drop(columns="label").to_numpy(np.float32)
    y = tr["label"].to_numpy().astype(int)

    crops = pick_crops(img, brain, args.crops)
    # each retrain sees a different random 90% of the labels and a different seed,
    # so agreement between runs measures how much results depend on the training draw
    subsets = [np.random.default_rng(s).random(len(y)) < 0.9 for s in range(args.seeds)]
    olds = [old_detector(x[k], y[k], s) for s, k in enumerate(subsets)]
    news = [RockClassifier(random_state=s).fit(x[k], y[k]) for s, k in enumerate(subsets)]
    rows = []
    for region, r, c in crops:
        sub = np.asarray(img[r : r + CROP, c : c + CROP], dtype=np.float32)
        alt = sub * 0.6 + 40  # same scene, different gain and offset
        area_km2 = CROP * CROP * geo.scale_m**2 / 1e6
        res: dict[str, dict] = {}
        for name, models, fn in (
            ("old", olds, lambda m, im: run_old(m, im)),
            ("new", news, lambda m, im: run_new(m, im, geo)),
        ):
            runs = [fn(m, sub) for m in models]
            dfs = [d for d, _ in runs]
            times = [t for _, t in runs]
            gain_df, _ = fn(models[0], alt)
            pairs = [
                0.5 * (match_fraction(dfs[i], dfs[j]) + match_fraction(dfs[j], dfs[i]))
                for i in range(len(dfs))
                for j in range(i + 1, len(dfs))
            ]
            counts = np.array([len(d) for d in dfs], float)
            res[name] = {
                "dfs": dfs,
                "seconds": float(np.mean(times)),
                "px_per_s": CROP * CROP / float(np.mean(times)),
                "rocks": float(counts.mean()),
                "density_per_km2": float(counts.mean() / area_km2),
                "count_cv": float(counts.std() / max(counts.mean(), 1)),
                "retrain_agreement": float(np.mean(pairs)) if pairs else float("nan"),
                "gain_agreement": 0.5 * (match_fraction(dfs[0], gain_df) + match_fraction(gain_df, dfs[0])),
            }
        rows.append(
            {
                "region": region,
                "row": r,
                "col": c,
                **{f"{k}_{m}": v for k in ("old", "new") for m, v in res[k].items() if m != "dfs"},
                "new_found_by_old": match_fraction(res["new"]["dfs"][0], res["old"]["dfs"][0]),
                "old_found_by_new": match_fraction(res["old"]["dfs"][0], res["new"]["dfs"][0]),
            }
        )
        print(rows[-1], flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
