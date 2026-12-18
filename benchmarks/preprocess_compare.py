"""Which preprocessing and which classifier? Accuracy on held-out sets, and speed.

Every labelled patch set is held out in turn (leave one set out): the model
is trained on the others and scored on it, so each score is on a scene or
product it never saw. Sets: the PSP_001410 training and test CSVs, the
ESP_016287 RDR patches and the 184 hand-labelled big-rock candidates from 13
scenes (rocks of 1.5 m and up, mostly hard negatives).

Reported per combination: ROC AUC and average precision on each held-out
set and on all held-out predictions pooled, F1 at 0.5, Brier score, expected
calibration error, and single-thread throughput (preprocessing plus
prediction, patches per second). The production classifier's held-out
ROC and precision-recall curves and calibration are saved for plotting.

    python benchmarks/preprocess_compare.py --training training/ \
        --out benchmarks/results/preprocess_compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_all import load_sets  # noqa: E402

from rockdetector.preprocess import PREPROCESSORS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ("shadow_features", "hgb")


def _lightgbm(seed: int):
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.08,
        num_leaves=31,
        class_weight="balanced",
        random_state=seed,
        verbose=-1,
    )


MODELS: dict[str, Callable[[int], object]] = {
    "hgb": lambda s: HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=s,
    ),
    "hgb_small": lambda s: HistGradientBoostingClassifier(
        max_iter=60,
        learning_rate=0.12,
        max_leaf_nodes=15,
        class_weight="balanced",
        early_stopping=False,
        random_state=s,
    ),
    "lightgbm": _lightgbm,
    "random_forest": lambda s: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=s
    ),
    "extra_trees": lambda s: ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=s
    ),
    "logistic": lambda s: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=s)
    ),
    "mlp": lambda s: make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=400, early_stopping=True, random_state=s
        ),
    ),
}


def load_all(training: Path, big: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    sets = load_sets(training, None, None)
    with np.load(big) as b:
        sets["Big-rock candidates, 13 scenes"] = (b["x"].astype(np.float32), b["y"].astype(np.int64))
    return sets


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: mean |predicted - observed| over probability bins, weighted by count."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(y))


def held_out(sets, prep: str, model: str, seeds: int) -> dict:
    """Leave-one-set-out predictions, averaged over seeds."""
    f = PREPROCESSORS[prep]
    feats = {k: f(x) for k, (x, _) in sets.items()}
    out = {}
    for held in sets:
        xs = np.vstack([feats[k] for k in sets if k != held])
        ys = np.concatenate([sets[k][1] for k in sets if k != held])
        p = np.zeros(len(sets[held][1]))
        for s in range(seeds):
            est = MODELS[model](s)
            est.fit(xs, ys)
            p += est.predict_proba(feats[held])[:, 1] / seeds
        out[held] = p
    return out


def summarise(sets, preds: dict) -> dict:
    rows = {}
    for k, p in preds.items():
        y = sets[k][1]
        rows[k] = {
            "AUC": float(roc_auc_score(y, p)),
            "AP": float(average_precision_score(y, p)),
            "F1": float(f1_score(y, p >= 0.5)),
            "n": int(len(y)),
            "rocks": int(y.sum()),
        }
    y = np.concatenate([sets[k][1] for k in preds])
    p = np.concatenate([preds[k] for k in preds])
    pooled = {
        "AUC": float(roc_auc_score(y, p)),
        "AP": float(average_precision_score(y, p)),
        "F1": float(f1_score(y, p >= 0.5)),
        "brier": float(brier_score_loss(y, p)),
        "ECE": ece(y, p),
    }
    # mean over sets, so the large training CSV does not dominate
    mean = {m: float(np.mean([r[m] for r in rows.values()])) for m in ("AUC", "AP", "F1")}
    return {"per_set": rows, "pooled": pooled, "mean_over_sets": mean}


def throughput(sets, prep: str, model: str, n: int = 50_000) -> float:
    """Patches per second on one thread, preprocessing plus prediction, for a model fitted on all sets."""
    x = np.vstack([x for x, _ in sets.values()])
    y = np.concatenate([y for _, y in sets.values()])
    f = PREPROCESSORS[prep]
    est = MODELS[model](0).fit(f(x), y)
    batch = np.resize(x, (n, x.shape[1]))
    with threadpool_limits(1):
        est.predict_proba(f(batch[:1000]))  # warm up
        t0 = time.perf_counter()
        est.predict_proba(f(batch))
        dt = time.perf_counter() - t0
    return n / dt


def curves(sets, preds: dict) -> dict:
    """ROC, precision-recall and reliability curves of pooled held-out predictions, thinned for plotting."""
    y = np.concatenate([sets[k][1] for k in preds])
    p = np.concatenate([preds[k] for k in preds])
    out = {"pooled": _curve(y, p)}
    for k in preds:
        out[k] = _curve(sets[k][1], preds[k])
    bins = np.linspace(0, 1, 11)
    idx = np.minimum(np.digitize(p, bins) - 1, 9)
    out["reliability"] = [
        {
            "p_mean": float(p[idx == b].mean()),
            "observed": float(y[idx == b].mean()),
            "n": int((idx == b).sum()),
        }
        for b in range(10)
        if (idx == b).any()
    ]
    return out


def _curve(y: np.ndarray, p: np.ndarray, points: int = 120) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    keep_r = np.unique(np.linspace(0, len(fpr) - 1, min(points, len(fpr))).astype(int))
    keep_p = np.unique(np.linspace(0, len(prec) - 1, min(points, len(prec))).astype(int))
    return {
        "fpr": np.round(fpr[keep_r], 4).tolist(),
        "tpr": np.round(tpr[keep_r], 4).tolist(),
        "recall": np.round(rec[keep_p], 4).tolist(),
        "precision": np.round(prec[keep_p], 4).tolist(),
        "AUC": float(roc_auc_score(y, p)),
        "AP": float(average_precision_score(y, p)),
        "base_rate": float(y.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--training", required=True)
    ap.add_argument("--big", default=str(ROOT / "benchmarks" / "data" / "big_rock_patches.npz"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument(
        "--only", nargs="*", help="run only these preprocess:model pairs, e.g. original_zscore:random_forest"
    )
    args = ap.parse_args()
    sets = load_all(Path(args.training), Path(args.big))
    combos = [(p, "hgb") for p in PREPROCESSORS] + [("shadow_features", m) for m in MODELS if m != "hgb"]
    combos += [("zscore", m) for m in ("logistic", "mlp", "random_forest")]
    if args.only:
        combos = [tuple(c.split(":", 1)) for c in args.only]
    results = []
    prod_preds = None
    for prep, model in combos:
        seeds = 1 if model == "logistic" else args.seeds
        with threadpool_limits(2):
            preds = held_out(sets, prep, model, seeds)
        row = {"preprocess": prep, "model": model, **summarise(sets, preds)}
        row["patches_per_s"] = throughput(sets, prep, model)
        results.append(row)
        if (prep, model) == PRODUCTION:
            prod_preds = preds
        print(
            f"{prep:28s} {model:14s} AUC {row['mean_over_sets']['AUC']:.3f} "
            f"AP {row['mean_over_sets']['AP']:.3f} "
            f"pooled AUC {row['pooled']['AUC']:.3f} {row['patches_per_s']:,.0f}/s",
            flush=True,
        )
    out = {
        "sets": {k: {"n": int(len(y)), "rocks": int(y.sum())} for k, (_, y) in sets.items()},
        "protocol": "leave one labelled set out; scores on the held-out set; mean over sets and pooled",
        "production": {"preprocess": PRODUCTION[0], "model": PRODUCTION[1]},
        "results": results,
        "curves": curves(sets, prod_preds) if prod_preds is not None else None,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
