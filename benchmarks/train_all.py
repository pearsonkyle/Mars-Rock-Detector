"""Train the classifier on every labelled patch set, after checking each set held out.

Sets: the PSP_001410 training and test CSVs, the ESP_016287 RDR patches
(10-bit, labelled separately), and any hand labels from the labelling page.
For each set, a model trained on all the others is scored on it, next to the
current saved model. The final model is then trained on everything.

Usage:
    python benchmarks/train_all.py --training training/ --out models/rock_hgb.joblib \
        [--labels rock_labels.csv --candidates labelling/candidates.npz] [--report report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_models import load_csv, load_pickles, scores  # noqa: E402

from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.training import demo_label_patches, labelled_patches, parse_label_csv  # noqa: E402


def load_sets(
    training: Path,
    labels: str | None,
    candidates: str | None,
    tile_patches: str | None = None,
    demo_labels: list[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    sets = {
        "PSP_001410 train CSV": load_csv(training / "training_data_121.csv"),
        "PSP_001410 test CSV": load_csv(training / "testing_data_121.csv"),
        "ESP_016287 RDR patches": load_pickles(training / "ESP_016287_2205_RED"),
    }
    if labels and candidates:
        with np.load(candidates) as c:
            x, y = labelled_patches(c["ids"], c["patches"], parse_label_csv(labels))
        if len(y):
            sets["Hand labels, ten scenes"] = (x.astype(np.float32), y)
    if tile_patches:
        with np.load(tile_patches) as t:
            if len(t["y"]):
                sets["Whole-tile labels, ten scenes"] = (t["x"].astype(np.float32), t["y"])
    for path in demo_labels or []:
        with open(path) as fh:
            x, y = demo_label_patches(json.load(fh))
        if len(y):
            sets[f"Browser demo labels ({Path(path).name})"] = (x, y)
    return sets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--training", required=True)
    ap.add_argument("--current", default="models/rock_hgb.joblib", help="model to compare against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--candidates")
    ap.add_argument("--tile-patches", help="patches from benchmarks/score_tiles.py")
    ap.add_argument("--demo-labels", nargs="*", help="label files downloaded from web/index.html")
    ap.add_argument("--report")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    sets = load_sets(Path(args.training), args.labels, args.candidates, args.tile_patches, args.demo_labels)
    current = RockClassifier.load(args.current)
    report: dict = {"sets": {k: {"n": int(len(y)), "rocks": int(y.sum())} for k, (_, y) in sets.items()}}
    rows = []
    for held, (xt, yt) in sets.items():
        xs = np.vstack([x for k, (x, _) in sets.items() if k != held])
        ys = np.concatenate([y for k, (_, y) in sets.items() if k != held])
        runs = [
            scores(yt, RockClassifier(random_state=s).fit(xs, ys).predict_proba(xt), 0.5)
            for s in range(args.seeds)
        ]
        held_out = {m: float(np.mean([r[m] for r in runs])) for m in runs[0]}
        rows.append({"held_out": held, "model": "trained on the other sets", **held_out})
        rows.append(
            {"held_out": held, "model": "current model", **scores(yt, current.predict_proba(xt), 0.5)}
        )
        print(held, {k: round(v, 3) for k, v in held_out.items()}, flush=True)
    report["held_out"] = rows
    x = np.vstack([x for x, _ in sets.values()])
    y = np.concatenate([y for _, y in sets.values()])
    model = RockClassifier(random_state=0).fit(x, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    report["final"] = {"n": int(len(y)), "rocks": int(y.sum()), "path": args.out}
    print(f"Trained on {len(y)} patches ({y.sum()} rocks) from {len(sets)} sets; saved {args.out}")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
