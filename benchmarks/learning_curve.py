"""Learning curve: does the classifier still gain from more labelled patches?

Each labelled set is held out in turn; the model is trained on a random
fraction of the other sets (three seeds per fraction) and scored on the
held-out set. A curve that is still rising at 100% means more labels help.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_models import scores  # noqa: E402
from train_all import load_sets  # noqa: E402

from rockdetector.classifier import RockClassifier  # noqa: E402

FRACTIONS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def curve(
    sets: dict[str, tuple[np.ndarray, np.ndarray]], held: str, seeds: int
) -> list[dict[str, float]]:
    """Mean held-out scores for each training fraction."""
    xt, yt = sets[held]
    xs = np.vstack([x for k, (x, _) in sets.items() if k != held])
    ys = np.concatenate([y for k, (_, y) in sets.items() if k != held])
    rows = []
    for frac in FRACTIONS:
        runs = []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(ys))[: max(50, int(round(frac * len(ys))))]
            model = RockClassifier(random_state=seed).fit(xs[idx], ys[idx])
            runs.append(scores(yt, model.predict_proba(xt), 0.5))
        row = {"fraction": frac, "n_train": int(round(frac * len(ys)))}
        for m in runs[0]:
            row[m] = float(np.mean([r[m] for r in runs]))
            row[f"{m}_sd"] = float(np.std([r[m] for r in runs]))
        rows.append(row)
        print(held, frac, {k: round(v, 3) for k, v in row.items() if "_sd" not in k}, flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--training", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--candidates")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sets = load_sets(Path(args.training), args.labels, args.candidates)
    out = {held: curve(sets, held, args.seeds) for held in sets}
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
