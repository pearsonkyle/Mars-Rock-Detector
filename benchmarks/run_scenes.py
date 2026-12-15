"""Detect and analyse every scene in a catalog, resuming where it left off.

The catalog is JSON: {observation: {ortho, ortho_lbl, rdr_lbl, dem}} with
URLs; files are expected under ``--data/<observation>/<basename>`` (a
DEM shared by two observations may sit in either folder).

    python benchmarks/run_scenes.py --catalog catalog.json --data scenes/ \
        --masks images/ --out runs/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rockdetector.cli import main as cli  # noqa: E402


def locate(data: Path, url: str, timeout: float = 7200) -> Path:
    """Wait until a downloaded file (marked by ``<file>.ok``) exists, then return it."""
    name = os.path.basename(url)
    t0 = time.time()
    while True:
        hits = [p for p in data.glob(f"*/{name}") if Path(str(p) + ".ok").exists()]
        if hits:
            return hits[0]
        if time.time() - t0 > timeout:
            raise TimeoutError(name)
        time.sleep(15)


def decode(jp2: Path, cache: Path) -> Path:
    """Decode a JPEG2000 once into a .npy cache that can be memory-mapped."""
    out = cache / (jp2.stem + ".npy")
    if not out.exists():
        import glymur

        glymur.set_option("lib.num_threads", 4)
        img = glymur.Jp2k(str(jp2))[:]
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, img)
        tmp.rename(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", default=str(ROOT / "images"))
    ap.add_argument("--model", default=str(ROOT / "models" / "rock_hgb.joblib"))
    ap.add_argument("--cache", default="cache/")
    ap.add_argument("--out", default="runs/")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    cat = json.loads(Path(args.catalog).read_text())
    data, cache, out = Path(args.data), Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    for obs, urls in cat.items():
        if args.only and obs not in args.only:
            continue
        run = out / obs
        run.mkdir(parents=True, exist_ok=True)
        print(f"== {obs}", flush=True)
        jp2 = locate(data, urls["ortho"])
        lbl = locate(data, urls["ortho_lbl"])
        rdr = locate(data, urls["rdr_lbl"])
        dem = locate(data, urls["dem"])
        mask = Path(args.masks) / f"{obs}_RED_A_01_ORTHO_classifier_mask.png"
        npy = decode(jp2, cache)
        rocks = run / npy.stem / "rocks.csv"
        if not rocks.exists():
            cli(
                [
                    "detect",
                    "-i",
                    str(npy),
                    "--label",
                    str(lbl),
                    "--sun-label",
                    str(rdr),
                    "--model",
                    args.model,
                    "-o",
                    str(run),
                ]
            )
        common = [
            "--rocks",
            str(rocks),
            "-i",
            str(npy),
            "--georef",
            str(jp2),
            "--label",
            str(lbl),
            "--dem",
            str(dem),
            "-b",
            str(mask),
        ]
        for box, rel, sub in ((100, 3.0, "analysis_100m"), (20, 1.5, "analysis_20m")):
            if not (run / sub / "region_summary.csv").exists():
                cli(["analyze", *common, "-o", str(run / sub), "--box-m", str(box), "--max-rel", str(rel)])
        (run / "paths.json").write_text(
            json.dumps(
                {
                    "npy": str(npy),
                    "jp2": str(jp2),
                    "label": str(lbl),
                    "rdr": str(rdr),
                    "dem": str(dem),
                    "mask": str(mask),
                }
            )
        )
        print(f"== {obs} done", flush=True)


if __name__ == "__main__":
    main()
