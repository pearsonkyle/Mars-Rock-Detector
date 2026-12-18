"""Static figures for the README from detect, analyze and validation outputs.

    python benchmarks/report_figures.py --image scene.npy --label ORTHO.LBL \
        --georef ORTHO.JP2 --dem DTM.IMG --rocks analysis/rocks_with_terrain.csv \
        --old-mask output/<image>/rock_mask_0.png --validation validation.json -o figures/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**40))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rockdetector import analysis  # noqa: E402

BC, OUT, OLD = "#c1121f", "#0b4f8a", "#8a8f99"
REL = LinearSegmentedColormap.from_list("rel", ["#18428c", "#5696c8", "#f0eee6", "#f0963c", "#b42814"])
plt.rcParams.update(
    {"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)


def layers_figure(img, rocks, old_mask, maps, itf, brain, r0, c0, size, path):
    sub = np.asarray(img[r0 : r0 + size, c0 : c0 + size], dtype=np.float32)
    lo, hi = np.percentile(sub, [0.5, 99.5])
    rr, cc = np.mgrid[0:size:4, 0:size:4]
    xs, ys = itf @ (c0 + cc + 2, r0 + rr + 2)
    dc, dr = ~maps.transform @ (xs, ys)
    h, w = maps.relative_elevation.shape
    dr = np.clip(np.floor(dr).astype(int), 0, h - 1)
    dc = np.clip(np.floor(dc).astype(int), 0, w - 1)
    rel = maps.relative_elevation[dr, dc]
    slope = maps.slope_deg[dr, dc]
    sel = rocks[(rocks.row >= r0) & (rocks.row < r0 + size) & (rocks.col >= c0) & (rocks.col < c0 + size)]
    inside = sel.region == "brain_coral"
    ext = [0, size * 0.25, size * 0.25, 0]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.9))
    ax[0].imshow(sub, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    om = old_mask[r0 : r0 + size, c0 : c0 + size] > 0
    ax[0].contour(
        np.linspace(0, size * 0.25, size),
        np.linspace(0, size * 0.25, size),
        om,
        [0.5],
        colors=OLD,
        linewidths=0.5,
    )
    ax[0].set_title(f"Old pipeline: {int(cv2.connectedComponents(om.astype(np.uint8))[0] - 1)} blobs")
    ax[1].imshow(sub, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    for m, col in ((inside, BC), (~inside, OUT)):
        s = sel[m]
        ax[1].scatter(
            (s.col - c0) * 0.25,
            (s.row - r0) * 0.25,
            s=(s.diameter_m * 3) ** 2 / 4,
            facecolors="none",
            edgecolors=col,
            linewidths=0.6,
        )
    ax[1].set_title(f"New detector: {len(sel)} rocks (carmine in brain coral)")
    im = ax[2].imshow(rel, cmap=REL, vmin=-2, vmax=2, extent=ext)
    ax[2].scatter((sel.col - c0) * 0.25, (sel.row - r0) * 0.25, s=2, c="k", alpha=0.5, linewidths=0)
    ax[2].set_title("Elevation vs 100 m plane, with rocks")
    fig.colorbar(im, ax=ax[2], fraction=0.046, label="m")
    im = ax[3].imshow(slope, cmap="magma", vmin=0, vmax=8, extent=ext)
    ax[3].set_title("Local slope")
    fig.colorbar(im, ax=ax[3], fraction=0.046, label="degrees")
    hb = np.array(
        [
            [
                analysis.mask_at(brain, img.shape, np.array([r0 + y]), np.array([c0 + x]))[0]
                for x in range(0, size, 8)
            ]
            for y in range(0, size, 8)
        ],
        float,
    )
    g = np.arange(0, size, 8) * 0.25
    for a in ax:
        a.contour(g, g, hb, [0.5], colors=BC, linewidths=1.6, linestyles="--")
        a.set_xlabel("m")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def validation_figure(val, path, whole_minutes):
    v = pd.DataFrame(val)
    old_px, new_px = v.old_px_per_s.mean(), v.new_px_per_s.mean()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].barh(["Old", "New"], [old_px / 1e3, new_px / 1e3], color=[OLD, "#10131a"])
    ax[0].set_xlabel("thousand pixels per second (4 CPU cores)")
    ax[0].set_title(f"Speed: {new_px / old_px:.0f}x faster")
    metrics = [
        ("retrain_agreement", "Same rocks after\nretraining"),
        ("gain_agreement", "Same rocks after\nbrightness change"),
    ]
    x = np.arange(len(metrics))
    ax[1].bar(x - 0.18, [v[f"old_{m}"].mean() * 100 for m, _ in metrics], 0.36, color=OLD, label="Old")
    ax[1].bar(x + 0.18, [v[f"new_{m}"].mean() * 100 for m, _ in metrics], 0.36, color="#10131a", label="New")
    ax[1].set_xticks(x, [n for _, n in metrics])
    ax[1].set_ylim(85, 100.5)
    ax[1].set_ylabel("%")
    ax[1].legend(frameon=False)
    ax[1].set_title("Reliability")
    ax[2].bar(["Old", "New"], [v.old_rocks.mean(), v.new_rocks.mean()], color=[OLD, "#10131a"])
    ax[2].set_title(f"Detections per crop; {v.new_found_by_old.mean() * 100:.0f}% of new are in old")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--georef", required=True)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--rocks", required=True)
    ap.add_argument("--old-mask", required=True)
    ap.add_argument("--brain-mask", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--row", type=int, default=16384)
    ap.add_argument("--col", type=int, default=13824)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--whole-minutes", type=float, default=float("nan"))
    ap.add_argument("-o", "--outdir", default="figures/")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    img = np.load(args.image, mmap_mode="r")
    rocks = pd.read_csv(args.rocks)
    old = cv2.imread(args.old_mask, cv2.IMREAD_GRAYSCALE)
    brain = (cv2.imread(args.brain_mask, cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    with rasterio.open(args.georef) as s:
        itf = s.transform
    with rasterio.open(args.dem) as s:
        maps = analysis.terrain_maps(s.read(1), s.transform, 100.0, s.nodata)
    layers_figure(
        img,
        rocks,
        old,
        maps,
        itf,
        brain,
        args.row,
        args.col,
        args.size,
        out / "rock_layers_brain_coral_edge.png",
    )
    validation_figure(
        json.loads(Path(args.validation).read_text()), out / "old_vs_new_validation.png", args.whole_minutes
    )


if __name__ == "__main__":
    main()
