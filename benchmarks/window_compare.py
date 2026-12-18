"""Window size and intensity scaling: which sees small, faint rocks best?

The PSP_001410 labels were cut at 19 x 19 px (training_data_361.csv and
testing_data_361.csv), so every smaller odd window can be cut from the same
labels around the same centre. For each window size and scaling the model
is trained on the training CSV and scored on the test CSV, and also by
5-fold cross-validation over both, so the comparison does not hang on one
split.

Faint windows are the third of windows with the least spread in the
central 11 x 11 px. Small shadows are the third of rocks with the fewest
pixels more than one standard deviation below the mean of that window,
scored against every background. AUC on those subsets shows whether a
setting helps where the detector is weakest.

    python benchmarks/window_compare.py --training training/ \
        --out benchmarks/results/window_compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocess_compare import MODELS  # noqa: E402

from rockdetector.preprocess import PREPROCESSORS, centre_crop  # noqa: E402

WINDOWS = (7, 9, 11, 13, 15, 17, 19)
SCALINGS = ("zscore", "original_zscore", "shadow_features", "original_shadow")


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pixels and labels from a LabelMaker CSV (last column ``label``)."""
    df = pd.read_csv(path)
    return df.drop(columns="label").to_numpy(np.float32), df["label"].to_numpy(np.int64)


def subsets(x19: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks for faint windows and for small rock shadows (plus all backgrounds)."""
    x11 = centre_crop(x19, 11)
    sd = x11.std(axis=1)
    faint = sd <= np.quantile(sd, 1 / 3)
    z = (x11 - x11.mean(axis=1, keepdims=True)) / (sd[:, None] + 1e-6)
    dark = (z < -1).sum(axis=1)
    cut = np.quantile(dark[y == 1], 1 / 3) if (y == 1).any() else 0
    small = (y == 0) | (dark <= cut)
    return {"faint": faint, "small_shadow": small}


def recall_at_precision(y: np.ndarray, p: np.ndarray, target: float = 0.9) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def score(y: np.ndarray, p: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    out = {
        "AUC": float(roc_auc_score(y, p)),
        "AP": float(average_precision_score(y, p)),
        "recall_at_p90": recall_at_precision(y, p),
    }
    for name, m in masks.items():
        if 0 < y[m].sum() < m.sum():
            out[f"AUC_{name}"] = float(roc_auc_score(y[m], p[m]))
    return out


def fit_predict(model: str, xtr, ytr, xte, seed: int = 0) -> np.ndarray:
    est = MODELS[model](seed)
    est.fit(xtr, ytr)
    return est.predict_proba(xte)[:, 1]


def run(train, test, ws: int, scaling: str, model: str, folds: int) -> dict:
    f = PREPROCESSORS[scaling]
    (xa, ya), (xb, yb) = train, test
    fa, fb = f(centre_crop(xa, ws)), f(centre_crop(xb, ws))
    split = score(yb, fit_predict(model, fa, ya, fb), subsets(xb, yb))
    xs, ys, fs = np.vstack([xa, xb]), np.concatenate([ya, yb]), np.vstack([fa, fb])
    p = np.zeros(len(ys))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=0).split(fs, ys):
        p[te] = fit_predict(model, fs[tr], ys[tr], fs[te])
    cv = score(ys, p, subsets(xs, ys))
    est = MODELS[model](0).fit(fa, ya)
    t = time.perf_counter()
    est.predict_proba(f(centre_crop(xa, ws)))
    rate = len(xa) / (time.perf_counter() - t)
    return {"window": ws, "scaling": scaling, "model": model, "split": split, "cv": cv, "patches_per_s": rate}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--training", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=["hgb", "random_forest"])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    root = Path(args.training)
    train = load_csv(root / "training_data_361.csv")
    test = load_csv(root / "testing_data_361.csv")
    rows = []
    for model in args.models:
        for scaling in SCALINGS:
            for ws in WINDOWS:
                with threadpool_limits(2):
                    r = run(train, test, ws, scaling, model, args.folds)
                rows.append(r)
                c = r["cv"]
                print(
                    f"{model:13s} {scaling:16s} {ws:2d}px CV AUC {c['AUC']:.3f} AP {c['AP']:.3f} "
                    f"faint {c.get('AUC_faint', float('nan')):.3f} "
                    f"small {c.get('AUC_small_shadow', float('nan')):.3f} "
                    f"R@P90 {c['recall_at_p90']:.3f} | split AUC {r['split']['AUC']:.3f} "
                    f"{r['patches_per_s']:,.0f}/s",
                    flush=True,
                )
                Path(args.out).write_text(json.dumps({"rows": rows}, indent=1))
    meta = {
        "data": "PSP_001410 LabelMaker labels cut at 19 px: train CSV and test CSV",
        "n_train": int(len(train[1])),
        "n_test": int(len(test[1])),
        "protocol": f"train CSV -> test CSV, and {args.folds}-fold CV over both",
    }
    Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
