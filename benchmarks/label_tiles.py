"""Cut whole tiles for exhaustive labelling, with the detector's rocks on each.

Candidate-by-candidate labels only say whether a detection is right; they
cannot say what the detector missed. On a whole tile the labeller confirms
or rejects every detection and marks every rock that was missed, which
gives precision and completeness by size (``benchmarks/score_tiles.py``).

Tiles are drawn at random from fully imaged ground, half inside and half
outside the brain coral mask, and the detector is run on the tile with a
margin of real image around it, as in a full-scene run.

    cd /home/user/data
    python benchmarks/label_tiles.py --runs runs --out site/label --per-scene 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.analysis import mask_at  # noqa: E402
from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.labels import ImageGeometry  # noqa: E402
from rockdetector.pipeline import find_rocks  # noqa: E402

MARGIN = 48


def pick_tiles(
    img: np.ndarray, mask: np.ndarray, n: int, size: int, rng: np.random.Generator
) -> list[tuple[int, int, bool]]:
    """Up to ``n`` tile origins (row, col, inside) on fully imaged ground, half inside the mask."""
    h, w = img.shape
    want = {True: n // 2, False: n - n // 2}
    out: list[tuple[int, int, bool]] = []
    for _ in range(20000):
        if not any(want.values()):
            break
        r = int(rng.integers(MARGIN, h - size - MARGIN))
        c = int(rng.integers(MARGIN, w - size - MARGIN))
        rr, cc = np.meshgrid(np.linspace(r, r + size - 1, 5), np.linspace(c, c + size - 1, 5), indexing="ij")
        vals = mask_at(mask, img.shape, rr.ravel(), cc.ravel()) > 0
        if vals.all() != vals.any():
            continue  # straddles the mask edge
        inside = bool(vals.all())
        if not want[inside]:
            continue
        block = np.asarray(img[r - MARGIN : r + size + MARGIN, c - MARGIN : c + size + MARGIN])
        if (block == 0).any():
            continue
        want[inside] -= 1
        out.append((r, c, inside))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument(
        "--model", default=str(Path(__file__).resolve().parents[1] / "models" / "rock_hgb.joblib")
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-scene", type=int, default=12)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    model = RockClassifier.load(args.model)
    rng = np.random.default_rng(args.seed)
    manifest: dict = {"size": args.size, "model_version": model.version, "tiles": []}
    for run in sorted(p for p in Path(args.runs).iterdir() if (p / "paths.json").exists()):
        paths = json.loads((run / "paths.json").read_text())
        img = np.load(paths["npy"], mmap_mode="r")
        mask = cv2.imread(paths["mask"], cv2.IMREAD_GRAYSCALE)
        geo = ImageGeometry.from_labels(paths["label"], paths["rdr"])
        for r, c, inside in pick_tiles(img, mask, args.per_scene, args.size, rng):
            block = np.asarray(img[r - MARGIN : r + args.size + MARGIN, c - MARGIN : c + args.size + MARGIN])
            rocks = find_rocks(block.astype(np.float32), model, geo, tile=4096)
            rocks["row"] -= MARGIN
            rocks["col"] -= MARGIN
            core = rocks[
                (rocks.row >= 0) & (rocks.row < args.size) & (rocks.col >= 0) & (rocks.col < args.size)
            ]
            tid = f"{run.name}_{r}_{c}"
            cv2.imwrite(str(out / "tiles" / f"{tid}.png"), block[MARGIN:-MARGIN, MARGIN:-MARGIN])
            manifest["tiles"].append(
                {
                    "id": tid,
                    "scene": run.name,
                    "row": r,
                    "col": c,
                    "inside": inside,
                    "scale_m": geo.scale_m,
                    "incidence_deg": geo.incidence_deg,
                    "sub_solar_azimuth_deg": geo.sub_solar_azimuth_deg,
                    "rocks": [
                        [round(float(x.row), 2), round(float(x.col), 2), round(float(x.diameter_m), 3)]
                        for x in core.itertuples()
                    ],
                }
            )
        print(run.name, flush=True)
    order = rng.permutation(len(manifest["tiles"]))
    manifest["tiles"] = [manifest["tiles"][i] for i in order]
    (out / "tiles.json").write_text(json.dumps(manifest, separators=(",", ":")))


if __name__ == "__main__":
    main()
