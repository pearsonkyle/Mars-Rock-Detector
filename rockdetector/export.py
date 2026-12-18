"""Export a trained classifier to plain JSON for the browser demo.

The file holds the linear gate, the boosted trees as flat node arrays and
the settings needed to reproduce :func:`rockdetector.pipeline.find_rocks`.
:func:`predict_from_export` is the reference evaluator that the browser
code is tested against.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .classifier import RockClassifier
from .shadows import ShadowParams

FORMAT = "rockdetector-trees/1"


def _tree(nodes: np.ndarray) -> dict[str, list]:
    if nodes["is_categorical"].any():
        raise ValueError("categorical splits are not supported by the export format")
    return {
        "feature": nodes["feature_idx"].astype(int).tolist(),
        "threshold": nodes["num_threshold"].astype(float).tolist(),
        "missing_left": nodes["missing_go_to_left"].astype(bool).tolist(),
        "left": nodes["left"].astype(int).tolist(),
        "right": nodes["right"].astype(int).tolist(),
        "leaf": nodes["is_leaf"].astype(bool).tolist(),
        "value": nodes["value"].astype(float).tolist(),
    }


def export_model(model: RockClassifier, params: ShadowParams | None = None) -> dict:
    """Describe ``model`` as a JSON-ready dict."""
    est = model.estimator
    if getattr(est, "n_trees_per_iteration_", 1) != 1:
        raise ValueError("only binary classifiers can be exported")
    gate = None
    if model.gate is not None:
        g = model.gate
        gate = {
            "weights": np.asarray(g.weights, dtype=float).ravel().tolist(),
            "intercept": float(g.intercept),
            "score_threshold": float(g.score_threshold),
            "min_z": float(g.min_z),
            "centre": int(g.centre),
        }
    return {
        "format": FORMAT,
        "package_version": __version__,
        "model_version": model.version,
        "window": int(model.window),
        "threshold": float(model.threshold),
        "baseline": float(np.ravel(est._baseline_prediction)[0]),
        "trees": [_tree(p[0].nodes) for p in est._predictors],
        "gate": gate,
        "shadow_params": asdict(params or ShadowParams()),
    }


def predict_from_export(doc: dict, features: np.ndarray) -> np.ndarray:
    """Rock probability for rows of ``features`` using an exported model."""
    x = np.asarray(features, dtype=np.float64)
    raw = np.full(len(x), doc["baseline"], dtype=np.float64)
    rows = np.arange(len(x))
    for t in doc["trees"]:
        feat = np.asarray(t["feature"])
        thr = np.asarray(t["threshold"])
        miss = np.asarray(t["missing_left"])
        left = np.asarray(t["left"])
        right = np.asarray(t["right"])
        leaf = np.asarray(t["leaf"])
        node = np.zeros(len(x), dtype=np.int64)
        active = ~leaf[node]
        while active.any():
            n = node[active]
            v = x[rows[active], feat[n]]
            go_left = np.where(np.isnan(v), miss[n], v <= thr[n])
            node[active] = np.where(go_left, left[n], right[n])
            active = ~leaf[node]
        raw += np.asarray(t["value"])[node]
    return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)


def write_export(model_path: str | Path, out: str | Path) -> dict:
    """Load a saved classifier and write its export to ``out``."""
    doc = export_model(RockClassifier.load(model_path))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    return doc
