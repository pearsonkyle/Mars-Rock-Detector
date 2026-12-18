"""Compare the original random-forest ensemble with the new classifier.

Scores both on the in-distribution test CSV, on the independent
ESP_016287 patches, and on those patches rescaled to 8 bits (as in the
ORTHO JP2 products), at the thresholds each pipeline uses.

    python benchmarks/compare_models.py --training training/
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rockdetector.classifier import RockClassifier  # noqa: E402
from trainer import Ensembler  # noqa: E402


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    return df.drop(columns="label").to_numpy(np.float32), df["label"].to_numpy().astype(int)


def load_pickles(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for cls, lab in (("rock", 1), ("background", 0)):
        with open(folder / cls / "data.pkl", "rb") as fh:
            data = pickle.load(fh)
        xs += [np.asarray(d, np.float32).ravel() for d in data]
        ys += [lab] * len(data)
    return np.array(xs), np.array(ys)


def old_model(x: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.ensemble import RandomForestClassifier

    ens = Ensembler(
        [RandomForestClassifier(class_weight="balanced", random_state=seed + i, n_jobs=-1) for i in range(9)]
    )
    ens.fit(x, y)
    return lambda p: ens.predict(p, prob=True)[0][:, 1]


def scores(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    return {
        "AUC": roc_auc_score(y, p),
        "AP": average_precision_score(y, p),
        "precision": precision_score(y, p >= thr),
        "recall": recall_score(y, p >= thr),
        "F1": f1_score(y, p >= thr),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--training", default="training/")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", help="also write the table as JSON records")
    args = ap.parse_args()
    tdir = Path(args.training)
    xtr, ytr = load_csv(tdir / "training_data_121.csv")
    sets = {"test CSV": load_csv(tdir / "testing_data_121.csv")}
    esp = load_pickles(tdir / "ESP_016287_2205_RED")
    sets["ESP_016287"] = esp
    sets["ESP_016287, 8-bit"] = (np.floor(esp[0] / 4), esp[1])
    rows = []
    for seed in range(args.seeds):
        old = old_model(xtr, ytr, seed * 10)
        new = RockClassifier(random_state=seed).fit(xtr, ytr)
        for name, (x, y) in sets.items():
            rows.append({"model": "old RF ensemble @0.6", "set": name, **scores(y, old(x), 0.6)})
            rows.append({"model": "new HGB @0.5", "set": name, **scores(y, new.predict_proba(x), 0.5)})
    df = pd.DataFrame(rows).groupby(["set", "model"], sort=False).mean().round(3)
    print(df.to_string())
    if args.json:
        Path(args.json).write_text(df.reset_index().to_json(orient="records", indent=1))


if __name__ == "__main__":
    main()
