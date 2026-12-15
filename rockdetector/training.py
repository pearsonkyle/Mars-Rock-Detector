"""Turn hand labels of sampled candidates into extra training patches."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np

LABELS = {"rock": 1, "not": 0, "unsure": None}


def candidate_key(candidate_id: str) -> str:
    """Map a sampler id ``scene:row:col`` to the labelling page's ``scene_row_col``."""
    return candidate_id.replace(":", "_")


def parse_label_csv(path: str | Path) -> dict[str, str]:
    """Read the labelling page's CSV (scene,row,col,label) into ``{key: label}``."""
    out: dict[str, str] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            label = row["label"].strip()
            if label not in LABELS:
                raise ValueError(f"unknown label {label!r}")
            out[f"{row['scene']}_{int(row['row'])}_{int(row['col'])}"] = label
    return out


def labelled_patches(
    ids: np.ndarray, patches: np.ndarray, labels: Mapping[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    """Patches and 0/1 targets for candidates labelled rock or not; unsure ones are dropped."""
    keep: list[int] = []
    target: list[int] = []
    for i, cid in enumerate(ids):
        value = LABELS.get(labels.get(candidate_key(str(cid)), "unsure"))
        if value is not None:
            keep.append(i)
            target.append(value)
    arr = np.asarray(patches)
    x = arr[keep].reshape(len(keep), arr.shape[1])
    return x, np.asarray(target, dtype=np.int64)
