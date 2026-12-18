"""Sample rock candidates from HiRISE scenes for hand labelling.

Candidates are local probability maxima of the current classifier, drawn
in three strata (likely not a rock, uncertain, likely a rock) so a few
hundred labels add the most information. Each candidate keeps its 11 x 11
training patch and a 33 x 33 context crop. The crops are packed into one
lossless WebP sprite sheet per scene for the labelling page.

Usage:
    python benchmarks/sample_labels.py --catalog catalog.json --data scenes/ \
        --model models/rock_hgb.joblib --out labelling/ --per-scene 80
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from scipy.ndimage import maximum_filter

from rockdetector.analysis import mask_at
from rockdetector.classifier import RockClassifier
from rockdetector.inference import probability_tile
from rockdetector.labels import ImageGeometry

CONTEXT = 33
STRATA = ((0.05, 0.3, 0.3), (0.3, 0.7, 0.4), (0.7, 1.01, 0.3))
SPRITE_COLS = 10


def local_maxima(prob: np.ndarray, lo: float, margin: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of 5 x 5 probability peaks above ``lo``, away from the edges."""
    peak = (prob == maximum_filter(prob, size=5)) & (prob >= lo)
    peak[:margin] = peak[-margin:] = False
    peak[:, :margin] = peak[:, -margin:] = False
    return np.nonzero(peak)


def pick_strata(probs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of up to ``n`` candidates split across the probability strata."""
    chosen: list[np.ndarray] = []
    for lo, hi, share in STRATA:
        idx = np.flatnonzero((probs >= lo) & (probs < hi))
        k = min(len(idx), round(n * share))
        if k:
            chosen.append(rng.choice(idx, size=k, replace=False))
    return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)


def sample_scene(
    jp2: Path,
    mask: np.ndarray | None,
    model: RockClassifier,
    n: int,
    rng: np.random.Generator,
    window: int = 512,
    n_windows: int = 12,
) -> list[dict]:
    """Draw about ``n`` candidates from random windows of one scene."""
    half = CONTEXT // 2
    found: list[dict] = []
    with rasterio.open(jp2) as src:
        h, w = src.shape
        tries = 0
        while len(found) < n_windows and tries < n_windows * 10:
            tries += 1
            r0 = int(rng.integers(0, h - window))
            c0 = int(rng.integers(0, w - window))
            img = src.read(1, window=Window(c0, r0, window, window))
            if (img == 0).mean() > 0.01:
                continue
            prob = probability_tile(img, model, nodata=0)
            rr, cc = local_maxima(prob, STRATA[0][0], half + 1)
            for r, c in zip(rr, cc, strict=True):
                found.append(
                    {
                        "row": r0 + int(r),
                        "col": c0 + int(c),
                        "prob": float(prob[r, c]),
                        "context": img[r - half : r + half + 1, c - half : c + half + 1].copy(),
                    }
                )
        shape = (h, w)
    if not found:
        return []
    keep = pick_strata(np.array([f["prob"] for f in found]), n, rng)
    out = [found[i] for i in keep]
    if mask is not None:
        inside = mask_at(mask, shape, np.array([f["row"] for f in out]), np.array([f["col"] for f in out]))
        for f, v in zip(out, inside, strict=True):
            f["inside"] = bool(v)
    return out


def write_sprite(crops: list[np.ndarray], path: Path) -> None:
    """Pack 33 x 33 crops into a lossless WebP grid, SPRITE_COLS wide."""
    rows = -(-len(crops) // SPRITE_COLS)
    sheet = np.zeros((rows * CONTEXT, SPRITE_COLS * CONTEXT), dtype=np.uint8)
    for i, crop in enumerate(crops):
        r, c = divmod(i, SPRITE_COLS)
        sheet[r * CONTEXT : (r + 1) * CONTEXT, c * CONTEXT : (c + 1) * CONTEXT] = crop
    Image.fromarray(sheet).save(path, lossless=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--data", required=True, help="folder holding the downloaded scenes")
    ap.add_argument("--masks", default=str(Path(__file__).resolve().parents[1] / "images"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-scene", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    catalog = json.loads(Path(args.catalog).read_text())
    model = RockClassifier.load(args.model)
    out = Path(args.out)
    (out / "sprites").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest: list[dict] = []
    scenes: dict[str, dict] = {}
    patches: list[np.ndarray] = []
    half, inner = CONTEXT // 2, model.window // 2
    for obs, urls in catalog.items():
        jp2 = next(Path(args.data).rglob(Path(urls["ortho"]).name))
        mask_path = Path(args.masks) / f"{obs}_RED_A_01_ORTHO_classifier_mask.png"
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127 if mask_path.exists() else None
        geo = ImageGeometry.from_labels(
            next(Path(args.data).rglob(Path(urls["ortho_lbl"]).name)),
            next(Path(args.data).rglob(Path(urls["rdr_lbl"]).name)),
        )
        scenes[obs] = {
            "scale_m": geo.scale_m,
            "incidence": geo.incidence_deg,
            "azimuth": geo.sub_solar_azimuth_deg,
        }
        cands = sample_scene(jp2, mask, model, args.per_scene, rng)
        write_sprite([c["context"] for c in cands], out / "sprites" / f"{obs}.webp")
        for i, c in enumerate(cands):
            patches.append(c["context"][half - inner : half + inner + 1, half - inner : half + inner + 1])
            manifest.append(
                {
                    "id": f"{obs}:{c['row']}:{c['col']}",
                    "scene": obs,
                    "sprite": i,
                    "row": c["row"],
                    "col": c["col"],
                    "prob": round(c["prob"], 3),
                    "inside": c.get("inside"),
                }
            )
        print(obs, len(cands), flush=True)
    np.savez_compressed(
        out / "candidates.npz",
        ids=np.array([m["id"] for m in manifest]),
        patches=np.stack(patches).reshape(len(patches), -1),
    )
    doc = {"context": CONTEXT, "cols": SPRITE_COLS, "scenes": scenes, "items": manifest}
    (out / "manifest.json").write_text(json.dumps(doc))


if __name__ == "__main__":
    main()
