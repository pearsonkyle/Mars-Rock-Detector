"""Score whole-tile labels and turn them into training patches.

    python benchmarks/score_tiles.py --manifest site/label/tiles.json \
        --labels tile_labels.json --runs /home/user/data/runs \
        --report benchmarks/results/tile_scores.json --patches tile_patches.npz

``tile_labels.json`` is the file the Label tab downloads. The patches file
holds 11x11 windows around each confirmed or missed rock (label 1) and each
rejected detection (label 0); ``benchmarks/train_all.py --tile-patches``
adds them as a training set of their own.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.tiles import parse_tile_labels, score_tiles, training_points  # noqa: E402

WINDOW = 11


def extract(points: list[dict], runs: Path) -> tuple[np.ndarray, np.ndarray]:
    half = WINDOW // 2
    xs, ys = [], []
    for scene in sorted({p["scene"] for p in points}):
        paths = json.loads((runs / scene / "paths.json").read_text())
        img = np.load(
            Path(paths["npy"]) if Path(paths["npy"]).is_absolute() else runs.parent / paths["npy"],
            mmap_mode="r",
        )
        for p in (q for q in points if q["scene"] == scene):
            r, c = int(np.floor(p["row"])), int(np.floor(p["col"]))
            win = np.asarray(img[r - half : r + half + 1, c - half : c + half + 1], dtype=np.float32)
            if win.shape == (WINDOW, WINDOW) and (win != 0).all():
                xs.append(win.ravel())
                ys.append(p["label"])
    return np.array(xs, dtype=np.float32).reshape(-1, WINDOW * WINDOW), np.array(ys, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--runs", help="folder of scene runs, to cut training patches")
    ap.add_argument("--report", required=True)
    ap.add_argument("--patches")
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    labels = parse_tile_labels(json.loads(Path(args.labels).read_text()))
    report = score_tiles(manifest, labels)
    Path(args.report).write_text(json.dumps(report, indent=1))
    for b in report["by_size"]:
        print(b)
    if args.runs and args.patches:
        x, y = extract(training_points(manifest, labels), Path(args.runs))
        np.savez_compressed(args.patches, x=x, y=y)
        print(f"{len(y)} patches ({int(y.sum())} rocks) -> {args.patches}")


if __name__ == "__main__":
    main()
