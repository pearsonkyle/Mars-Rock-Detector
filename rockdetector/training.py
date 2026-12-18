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


DEMO_FORMAT = "rockdetector-labels/1"
DEMO_LABELS = {"rock": 1, "not_rock": 0}


def demo_label_patches(data: Mapping, window: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Patches and 0/1 targets from a label file exported by the browser demo (web/labels.js).

    Items labelled ``unsure`` and items whose patch is not ``window`` x ``window`` values are skipped.
    Raises ``ValueError`` for a file of another format or window size, or a patch that is not numeric.
    """
    if data.get("format") != DEMO_FORMAT:
        raise ValueError(f"not a {DEMO_FORMAT} file")
    if int(data.get("window", -1)) != window:
        raise ValueError(f"window must be {window}")
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for image in data.get("images", []):
        for item in image.get("items", []):
            target = DEMO_LABELS.get(item.get("label"))
            patch = item.get("patch")
            if target is None or not isinstance(patch, list) or len(patch) != window * window:
                continue
            try:
                arr = np.asarray(patch, dtype=np.float32)
            except (TypeError, ValueError) as err:
                raise ValueError("patch values must be numbers") from err
            if not np.all(np.isfinite(arr)):
                raise ValueError("patch values must be finite")
            xs.append(arr)
            ys.append(target)
    x = np.stack(xs) if xs else np.zeros((0, window * window), np.float32)
    return x, np.asarray(ys, dtype=np.int64)
