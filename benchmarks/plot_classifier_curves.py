"""Plot ROC, precision-recall and reliability curves from preprocess_compare.json.

    python benchmarks/plot_classifier_curves.py \
        --results benchmarks/results/preprocess_compare.json \
        --out benchmarks/results/classifier_curves.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-4, in fixed order (validated light-mode palette).
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK = "#191919"
MUTE = "#666666"
RULE = "#dddddd"


def _style(ax: plt.Axes, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=MUTE)
    ax.set_ylabel(ylabel, color=MUTE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=RULE, linewidth=0.8)
    ax.tick_params(colors=MUTE, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def plot(results: dict, out: Path) -> None:
    """Write a three-panel figure for the production preprocessing and model."""
    curves = results["curves"]
    sets = list(results["sets"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150)
    roc, pr, rel = axes
    for color, name in zip(COLORS, sets, strict=False):
        c = curves[name]
        label = f"{name} (AUC {c['AUC']:.3f}, AP {c['AP']:.3f})"
        roc.plot(c["fpr"], c["tpr"], color=color, linewidth=2, label=label)
        pr.plot(c["recall"], c["precision"], color=color, linewidth=2)
        pr.axhline(c["base_rate"], color=color, linewidth=1, linestyle=":")
    p = curves["pooled"]
    roc.plot(
        p["fpr"], p["tpr"], color=INK, linewidth=1.4, linestyle="--", label=f"Pooled (AUC {p['AUC']:.3f})"
    )
    pr.plot(p["recall"], p["precision"], color=INK, linewidth=1.4, linestyle="--")
    roc.plot([0, 1], [0, 1], color=MUTE, linewidth=0.8, linestyle=":")
    _style(roc, "False positive rate", "True positive rate")
    _style(pr, "Recall", "Precision")
    roc.set_title("ROC, each labelled set held out", color=INK, loc="left", fontsize=11)
    pr.set_title("Precision-recall (dotted: share of rocks)", color=INK, loc="left", fontsize=11)
    roc.legend(loc="lower right", fontsize=7.5, frameon=False)

    bins = curves["reliability"]
    xs = [b["p_mean"] for b in bins]
    ys = [b["observed"] for b in bins]
    rel.plot([0, 1], [0, 1], color=MUTE, linewidth=0.8, linestyle=":")
    rel.plot(xs, ys, color=COLORS[0], linewidth=2, marker="o", markersize=5)
    for x, y, b in zip(xs, ys, bins, strict=True):
        rel.annotate(
            f"n={b['n']}", (x, y), textcoords="offset points", xytext=(4, -12), fontsize=7, color=MUTE
        )
    _style(rel, "Predicted probability (bin mean)", "Observed share of rocks")
    rel.set_title("Calibration, pooled held-out windows", color=INK, loc="left", fontsize=11)
    prep, model = results["production"]["preprocess"], results["production"]["model"]
    fig.suptitle(f"Production classifier: {prep} + {model}", color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("benchmarks/results/preprocess_compare.json"))
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/classifier_curves.png"))
    args = ap.parse_args()
    with args.results.open() as fh:
        results = json.load(fh)
    plot(results, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
