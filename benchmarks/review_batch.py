"""Draw a new batch of rock candidates for review on the site's Label tab.

Only candidates that have not been shown before are drawn (none within a few
pixels of an earlier label or labelling candidate). Each scene contributes:

- near threshold: accepted rocks with probability 0.5 to 0.7, half inside brain coral;
- big rock: accepted rocks of 1.5 m and more whose confirmation was closest to failing;
- random check: accepted rocks drawn at random, for an unbiased precision estimate;
- below threshold: shadows scored 0.25 to 0.5 in a random crop, which the survey drops,
  for an estimate of what is missed.

The chips (one sprite sheet) and ``candidates.json`` use the big-rock mode's format, so the same
labelling view shows them.

    python benchmarks/review_batch.py --runs runs/ control_runs/ --out site/label/review \\
        --seen big_rock_labels.json labelling/manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.analysis import mask_at  # noqa: E402
from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.labels import ImageGeometry  # noqa: E402
from rockdetector.pipeline import find_rocks  # noqa: E402
from rockdetector.shadows import ShadowParams  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHIP = 160
CROP = 1024
MIN_D_M = 0.75
REASONS = ("near threshold", "big rock", "random check", "below threshold")
SMALL_D_M = 1.25  # rocks under this are 3-5 px across: the ones the survey's ~1 m limit is about
SMALL_REASONS = ("small, near threshold", "small, faint", "small, random check", "small, below threshold")


def load_seen(paths: list[str]) -> dict[str, np.ndarray]:
    """(row, col) of every earlier label or candidate, by scene, from the label files we have."""
    pts: dict[str, list[tuple[float, float]]] = {}
    for p in paths:
        data = json.loads(Path(p).read_text())
        if "labels" in data and isinstance(data["labels"], dict):  # big-rock label export
            rows = [(v.get("scene"), v.get("row"), v.get("col")) for v in data["labels"].values()]
        elif "items" in data:  # sampled labelling manifest
            rows = [(v["scene"], v["row"], v["col"]) for v in data["items"]]
        elif "candidates" in data:  # candidates.json of an earlier batch
            rows = [(v["scene"], v["row"], v["col"]) for v in data["candidates"]]
        else:
            raise ValueError(f"unknown label file: {p}")
        for scene, r, c in rows:
            if scene is not None and r is not None:
                pts.setdefault(scene, []).append((float(r), float(c)))
    return {k: np.asarray(v) for k, v in pts.items()}


def already_seen(
    df: pd.DataFrame, scene: str, seen: dict[str, np.ndarray], radius_px: float = 4
) -> np.ndarray:
    """True for rows within ``radius_px`` of anything shown before in this scene."""
    pts = seen.get(scene)
    if pts is None or not len(pts) or df.empty:
        return np.zeros(len(df), bool)
    d, _ = cKDTree(pts).query(df[["row", "col"]].to_numpy(), k=1)
    return d <= radius_px


def _balanced(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Up to n rows, half inside brain coral where there are enough."""
    if n <= 0 or pool.empty:
        return pool.iloc[:0]
    parts = []
    for region in ("brain_coral", "outside"):
        sub = pool[pool.region == region]
        k = min(len(sub), n // 2)
        if k:
            parts.append(sub.sample(k, random_state=int(rng.integers(1 << 31))))
    picked = pd.concat(parts) if parts else pool.iloc[:0]
    rest = pool.drop(picked.index)
    if len(picked) < n and len(rest):
        picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)), random_state=0)])
    return picked


def pick_reviews(
    rocks: pd.DataFrame,
    scene: str,
    seen: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_threshold: int = 6,
    n_big: int = 3,
    n_random: int = 5,
) -> pd.DataFrame:
    """Accepted rocks worth reviewing, tagged with the reason each was picked."""
    pool = rocks[(rocks.diameter_m >= MIN_D_M) & ~already_seen(rocks, scene, seen)]
    out = []
    near = _balanced(pool[pool.prob < 0.7], n_threshold, rng)
    out.append(near.assign(reason="near threshold"))
    pool = pool.drop(near.index)
    big = pool[pool.diameter_m >= 1.5]
    if n_big and len(big):
        # closest to failing confirmation: low classifier peak or soft edge
        margin = np.minimum((big.pmax - 0.99) / 0.01, (2.6 - big.edge_w.fillna(9)) / 2.6)
        big = big.assign(_m=margin).sort_values("_m").head(n_big * 4)
        picked = big.sample(min(n_big, len(big)), random_state=int(rng.integers(1 << 31))).drop(columns="_m")
        out.append(picked.assign(reason="big rock"))
        pool = pool.drop(picked.index)
    out.append(_balanced(pool, n_random, rng).assign(reason="random check"))
    return pd.concat(out)


def pick_small(
    rocks: pd.DataFrame,
    scene: str,
    seen: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_threshold: int = 6,
    n_faint: int = 4,
    n_random: int = 4,
) -> pd.DataFrame:
    """Accepted rocks of 0.75 to 1.25 m: near the threshold, faintest, and a random check."""
    pool = rocks[
        (rocks.diameter_m >= MIN_D_M) & (rocks.diameter_m < SMALL_D_M) & ~already_seen(rocks, scene, seen)
    ]
    out = []
    near = _balanced(pool[pool.prob < 0.7], n_threshold, rng)
    out.append(near.assign(reason="small, near threshold"))
    faint_cut = pool.contrast.quantile(0.1) if len(pool) else 0.0
    faint = _balanced(pool[pool.contrast <= faint_cut].drop(near.index, errors="ignore"), n_faint, rng)
    out.append(faint.assign(reason="small, faint"))
    rest = pool.drop(near.index).drop(faint.index, errors="ignore")
    out.append(_balanced(rest, n_random, rng).assign(reason="small, random check"))
    return pd.concat(out)


def below_threshold(
    img: np.ndarray,
    mask: np.ndarray,
    model: RockClassifier,
    geo: ImageGeometry,
    n: int,
    rng: np.random.Generator,
    max_d_m: float = np.inf,
) -> pd.DataFrame:
    """Shadows scored 0.25 to 0.5 in one random crop (the survey keeps 0.5 and up)."""
    h, w = img.shape
    for _ in range(200):
        r, c = int(rng.integers(0, h - CROP)), int(rng.integers(0, w - CROP))
        crop = np.ascontiguousarray(img[r : r + CROP, c : c + CROP])
        if np.mean(crop == 0) < 0.01:
            break
    else:
        return pd.DataFrame()
    df = find_rocks(crop, model, geo, ShadowParams(prob_threshold=0.25), tile=CROP)
    df = df[(df.prob < 0.5) & (df.diameter_m >= MIN_D_M) & (df.diameter_m < max_d_m)]
    if df.empty:
        return df
    df = df.assign(row=df.row + r, col=df.col + c)
    inside = mask_at(mask, img.shape, df.row.to_numpy(), df.col.to_numpy()) > 0
    df = df.assign(region=np.where(inside, "brain_coral", "outside"), level=1)
    return df.sample(min(n, len(df)), random_state=int(rng.integers(1 << 31))).assign(
        reason="below threshold" if np.isinf(max_d_m) else "small, below threshold"
    )


def scene_batch(
    run: Path,
    model: RockClassifier,
    seen: dict,
    rng: np.random.Generator,
    n_below: int,
    focus: str = "mixed",
) -> list[dict]:
    paths = json.loads((run / "paths.json").read_text())
    meta = json.loads(next(run.glob("*/detect_meta.json")).read_text())
    geo = ImageGeometry(meta["scale_m"], meta["incidence_deg"], meta["sub_solar_azimuth_deg"])
    img = np.load(paths["npy"], mmap_mode="r")  # paths are relative to the data folder: run from there
    mask_img = cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) if Path(paths["mask"]).exists() else None
    mask = (mask_img > 0).astype(np.uint8) if mask_img is not None else np.zeros((64, 64), np.uint8)
    terrain = run / "analysis_100m" / "rocks_with_terrain.csv"
    rocks = pd.read_csv(
        terrain,
        usecols=["row", "col", "prob", "diameter_m", "pmax", "edge_w", "level", "region", "contrast"],
    )
    rocks = rocks[rocks.region.isin(["brain_coral", "outside"])]
    if focus == "small":
        picked = pick_small(rocks, run.name, seen, rng)
        below = below_threshold(img, mask, model, geo, n_below, rng, max_d_m=SMALL_D_M)
    else:
        picked = pick_reviews(rocks, run.name, seen, rng)
        below = below_threshold(img, mask, model, geo, n_below, rng)
    if not below.empty:
        below = below[~already_seen(below, run.name, seen)]
        picked = pd.concat([picked, below])
    half = CHIP // 2
    h, w = img.shape
    out = []
    for _, q in picked.iterrows():
        r, c = int(round(q.row)), int(round(q.col))
        if r < half or c < half or r + half > h or c + half > w:
            continue
        out.append(
            {
                "id": f"{'sm' if focus == 'small' else 'rv'}_{run.name}_{r}_{c}",
                "scene": run.name,
                "row": float(q.row),
                "col": float(q.col),
                "diameter_m": float(q.diameter_m),
                "level": int(q.level),
                "inside": q.region == "brain_coral",
                "prob": float(q.prob),
                "reason": q.reason,
                "scale_m": geo.scale_m,
                "incidence_deg": geo.incidence_deg,
                "sub_solar_azimuth_deg": geo.sub_solar_azimuth_deg,
                "chip_row": r - half,
                "chip_col": c - half,
                "_chip": np.asarray(img[r - half : r + half, c - half : c + half]),
            }
        )
    return out


def write_sprite(cands: list[dict], path: Path) -> str:
    """Pack every candidate's chip into one square-ish sheet; record each chip's offset."""
    cols = max(1, math.ceil(math.sqrt(len(cands))))
    sheet = np.zeros((math.ceil(len(cands) / cols) * CHIP, cols * CHIP), np.uint8)
    for i, c in enumerate(cands):
        y, x = (i // cols) * CHIP, (i % cols) * CHIP
        sheet[y : y + CHIP, x : x + CHIP] = c.pop("_chip")
        c["sprite_x"], c["sprite_y"] = x, y
    cv2.imwrite(str(path), sheet)
    return path.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "rock_hgb.joblib"))
    ap.add_argument("--seen", nargs="*", default=[], help="earlier label files and candidate lists")
    ap.add_argument("--out", required=True)
    ap.add_argument("--below", type=int, default=3, help="below-threshold candidates per scene")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--focus", choices=["mixed", "small"], default="mixed")
    ap.add_argument("--batch", default="review-1", help="batch name stored with the candidates")
    args = ap.parse_args()
    reasons = SMALL_REASONS if args.focus == "small" else REASONS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = RockClassifier.load(args.model)
    seen = load_seen(args.seen)
    rng = np.random.default_rng(args.seed)
    cands: list[dict] = []
    for folder in args.runs:
        for run in sorted(p for p in Path(folder).iterdir() if (p / "paths.json").exists()):
            got = scene_batch(run, model, seen, rng, args.below, args.focus)
            cands += got
            print(run.name, len(got), {r: sum(c["reason"] == r for c in got) for r in reasons}, flush=True)
    cands = [cands[i] for i in rng.permutation(len(cands))]
    meta = {
        "chip_px": CHIP,
        "batch": args.batch,
        "reasons": list(reasons),
        "sprite": write_sprite(cands, out / "sprite.png"),
        "candidates": cands,
    }
    (out / "candidates.json").write_text(json.dumps(meta, indent=1))
    print("total", len(cands))


if __name__ == "__main__":
    main()
