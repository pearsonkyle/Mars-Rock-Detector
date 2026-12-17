"""Score hand-labelled big-rock candidates with the full-resolution check.

The labels (benchmarks/data/big_rock_labels.json) come from the Label tab's
big-rock mode: 208 candidates of 1.5 m and up from 13 brain coral scenes,
marked rock, not or unsure. This reports, for each pyramid level the
candidates came from, how many rocks and non-rocks pass
:func:`rockdetector.confirm.confirmed`. The thresholds were chosen on these
same labels, so the rates are in-sample.

    python benchmarks/big_rock_labels.py --runs runs/ extra_runs/ \
        --out benchmarks/results/big_rock_labels.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.classifier import RockClassifier  # noqa: E402
from rockdetector.confirm import ConfirmParams, confirm_scores, confirmed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", default=str(ROOT / "benchmarks" / "data" / "big_rock_labels.json"))
    ap.add_argument("--candidates", default=str(ROOT / "site" / "label" / "big" / "candidates.json"))
    ap.add_argument("--model", default=str(ROOT / "models" / "rock_hgb.joblib"))
    ap.add_argument("--out")
    args = ap.parse_args()
    labels = json.loads(Path(args.labels).read_text())["labels"]
    cands = {c["id"]: c for c in json.loads(Path(args.candidates).read_text())["candidates"]}
    runs = {p.name: p for folder in args.runs for p in Path(folder).iterdir() if (p / "paths.json").exists()}
    model = RockClassifier.load(args.model)
    rows = []
    for scene in sorted({cands[k]["scene"] for k in labels}):
        img = np.load(json.loads((runs[scene] / "paths.json").read_text())["npy"], mmap_mode="r")
        ids = [k for k in labels if cands[k]["scene"] == scene and labels[k]["v"] != "unsure"]
        table = pd.DataFrame([cands[k] for k in ids])
        scores = confirm_scores(img, table, model, float(table.scale_m.iloc[0]))
        for k, (_, s) in zip(ids, scores.iterrows()):
            rows.append({"id": k, "label": labels[k]["v"], "level": cands[k]["level"], **s.to_dict()})
    df = pd.DataFrame(rows)
    df["confirmed"] = confirmed(df, ConfirmParams())
    summary = (
        df.groupby(["level", "label"])["confirmed"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "kept"})
        .reset_index()
    )
    print(summary.to_string(index=False))
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {"summary": summary.to_dict(orient="records"), "params": ConfirmParams().__dict__}, indent=1
            )
        )


if __name__ == "__main__":
    main()
