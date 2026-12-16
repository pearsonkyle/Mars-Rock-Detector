"""Per-scene overlay images for the story site: a crop across the brain coral edge.

Each JPEG shows 1024 x 1024 image pixels (about 256 m), written at 768 px, of the ORTHO image with
the brain coral edge, every rock at or above the 3 px counting limit (pink
inside, cyan outside, circle = measured diameter) and a 50 m scale bar.

    python benchmarks/site_overlays.py --runs runs/ --out overlays/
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

SIZE = 1024
OUT_PX = 768  # written size, to keep each file under about 300 KB
PINK, CYAN, AMBER = (225, 92, 255), (255, 240, 79), (107, 197, 255)  # BGR


def edge_crop(img: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    """Top-left of the crop closest to half brain coral, half outside, fully imaged."""
    h, w = img.shape
    best, score = (0, 0), -1.0
    for r in range(0, h - SIZE, SIZE // 4):
        for c in range(0, w - SIZE, SIZE // 4):
            rr, cc = np.meshgrid(np.linspace(r, r + SIZE - 1, 9), np.linspace(c, c + SIZE - 1, 9))
            share = float((mask_at(mask, img.shape, rr.ravel(), cc.ravel()) > 0).mean())
            if np.any(np.asarray(img[r : r + SIZE : 32, c : c + SIZE : 32]) == 0):
                continue
            s = 1 - abs(share - 0.5) * 2
            if s > score:
                best, score = (r, c), s
    return best


def render(run: Path, min_px: float = 3.0) -> tuple[np.ndarray, dict]:
    paths = json.loads((run / "paths.json").read_text())
    meta = json.loads(next(run.glob("*/detect_meta.json")).read_text())
    scale = meta["scale_m"]
    img = np.load(paths["npy"], mmap_mode="r")
    mask = (cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    r0, c0 = edge_crop(img, mask)
    crop = np.asarray(img[r0 : r0 + SIZE, c0 : c0 + SIZE]).astype(np.float32)
    lo, hi = np.percentile(crop, [1, 99])
    g = np.clip((crop - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    # brain coral edge from the mask resampled to the crop
    rr, cc = np.mgrid[r0 : r0 + SIZE : 4, c0 : c0 + SIZE : 4]
    m = (mask_at(mask, img.shape, rr.ravel(), cc.ravel()) > 0).reshape(rr.shape).astype(np.uint8)
    m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        pts = cnt[:, 0, :]
        for i in range(0, len(pts) - 1, 16):  # dashed
            seg = pts[i : i + 9]
            if np.any((seg <= 1) | (seg >= SIZE - 2)):
                continue  # the crop's own border is not a brain coral edge
            cv2.polylines(out, [seg.reshape(-1, 1, 2)], False, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.polylines(out, [seg.reshape(-1, 1, 2)], False, AMBER, 2, cv2.LINE_AA)
    rocks = pd.read_csv(next(run.glob("*/rocks.csv")), usecols=["row", "col", "diameter_m"])
    sel = rocks[
        (rocks.row >= r0)
        & (rocks.row < r0 + SIZE)
        & (rocks.col >= c0)
        & (rocks.col < c0 + SIZE)
        & (rocks.diameter_m >= min_px * scale - 1e-9)
    ]
    inside = mask_at(mask, img.shape, sel.row.to_numpy(), sel.col.to_numpy()) > 0
    for (r, c, d), ins in zip(sel[["row", "col", "diameter_m"]].to_numpy(), inside):
        rad = max(3, int(round(d / scale / 2)) + 2)
        cen = (int(round(c - c0)), int(round(r - r0)))
        cv2.circle(out, cen, rad, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(out, cen, rad, PINK if ins else CYAN, 2, cv2.LINE_AA)
    bar = int(round(50 / scale))
    cv2.rectangle(out, (16, SIZE - 52), (40 + bar, SIZE - 12), (0, 0, 0), -1)
    cv2.line(out, (28, SIZE - 22), (28 + bar, SIZE - 22), (255, 255, 255), 4)
    cv2.putText(out, "50 m", (28, SIZE - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    area_in = float(m.mean()) * (SIZE * scale) ** 2 / 1e6
    area_out = (SIZE * scale) ** 2 / 1e6 - area_in
    import rasterio

    with rasterio.open(paths["jp2"]) as src:
        tf = src.transform
    x0, y0 = tf * (c0, r0)
    x1, y1 = tf * (c0 + SIZE, r0 + SIZE)
    info = {
        "scene": run.name,
        "crop_row": int(r0),
        "crop_col": int(c0),
        "size_px": SIZE,
        "scale_m": scale,
        "bounds_m": {"x_min": min(x0, x1), "x_max": max(x0, x1), "y_min": min(y0, y1), "y_max": max(y0, y1)},
        "crs_note": "ORTHO map projection (equirectangular, metres) of the scene's DTM product",
        "brain_coral_share": float(m.mean()),
        "rocks_inside": int(inside.sum()),
        "rocks_outside": int((~inside).sum()),
        "density_inside_per_km2": float(inside.sum() / area_in) if area_in > 0 else None,
        "density_outside_per_km2": float((~inside).sum() / area_out) if area_out > 0 else None,
    }
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for folder in args.runs:
        for run in sorted(p for p in Path(folder).iterdir() if (p / "paths.json").exists()):
            mask = json.loads((run / "paths.json").read_text())["mask"]
            if not Path(mask).exists() or cv2.imread(mask, cv2.IMREAD_GRAYSCALE).max() == 0:
                continue
            img, info = render(run)
            name = f"{run.name}_edge.jpg"
            img = cv2.resize(img, (OUT_PX, OUT_PX), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            info["image_px"] = OUT_PX
            index.append({"file": name, **info})
            print(name, info["rocks_inside"], info["rocks_outside"], flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
