"""Whole-tile labels: precision and completeness of the detector by rock size.

A labelled tile records, for each detection, whether it is a rock, and the
position (and, when dragged, the diameter) of every rock the detector
missed. Only tiles marked done are scored, because an unfinished tile
would count missed rocks as found.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SIZE_BINS: tuple[tuple[float, float], ...] = ((0.75, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 10.0))
VERDICTS = ("rock", "not", "unsure")


@dataclass(frozen=True)
class TileLabel:
    """One labelled tile."""

    done: bool
    verdicts: dict[int, str] = field(default_factory=dict)
    added: list[tuple[float, float, float | None]] = field(default_factory=list)


def parse_tile_labels(raw: dict) -> dict[str, TileLabel]:
    """Validate labels exported by the labelling page (``{tile_id: {...}}``)."""
    out: dict[str, TileLabel] = {}
    for tid, v in raw.items():
        verdicts = {}
        for k, val in (v.get("verdicts") or {}).items():
            if val not in VERDICTS:
                raise ValueError(f"tile {tid}: unknown verdict {val!r}")
            verdicts[int(k)] = val
        added = []
        for a in v.get("added") or []:
            row, col = float(a[0]), float(a[1])
            d = a[2] if len(a) > 2 else None
            added.append((row, col, None if d is None else float(d)))
        out[str(tid)] = TileLabel(done=bool(v.get("done")), verdicts=verdicts, added=added)
    return out


def _bin(d: float | None) -> int | None:
    if d is None:
        return None
    for i, (lo, hi) in enumerate(SIZE_BINS):
        if lo <= d < hi:
            return i
    return None


def score_tiles(manifest: dict, labels: dict[str, TileLabel]) -> dict:
    """Precision and completeness by size, and true rock counts by region, over finished tiles.

    Precision = confirmed / (confirmed + rejected) detections in a size bin.
    Completeness = confirmed / (confirmed + missed) in a size bin, with a
    missed rock binned by the diameter the labeller dragged. Unsure verdicts
    and missed rocks without a size are counted but left out of the ratios.
    """
    counts = [{"confirmed": 0, "rejected": 0, "missed": 0} for _ in SIZE_BINS]
    regions = {
        r: {"tiles": 0, "area_m2": 0.0, "detected": 0, "true_rocks": 0} for r in ("brain_coral", "outside")
    }
    unsure = 0
    unsized = 0
    used = []
    size = manifest.get("size", 0)
    for t in manifest["tiles"]:
        lab = labels.get(t["id"])
        if lab is None or not lab.done:
            continue
        used.append(t["id"])
        reg = regions["brain_coral" if t.get("inside") else "outside"]
        reg["tiles"] += 1
        reg["area_m2"] += (size * t.get("scale_m", 0)) ** 2
        reg["detected"] += len(t["rocks"])
        for i, rock in enumerate(t["rocks"]):
            v = lab.verdicts.get(i, "rock")  # untouched detections on a finished tile were accepted
            b = _bin(rock[2])
            if v == "unsure":
                unsure += 1
                continue
            if v == "rock":
                reg["true_rocks"] += 1
            if b is not None:
                counts[b]["confirmed" if v == "rock" else "rejected"] += 1
        for _, _, d in lab.added:
            reg["true_rocks"] += 1
            b = _bin(d)
            if d is None:
                unsized += 1
            elif b is not None:
                counts[b]["missed"] += 1
    by_size = []
    for (lo, hi), c in zip(SIZE_BINS, counts):
        det = c["confirmed"] + c["rejected"]
        true = c["confirmed"] + c["missed"]
        by_size.append(
            {
                "d_lo_m": lo,
                "d_hi_m": hi,
                **c,
                "precision": c["confirmed"] / det if det else None,
                "completeness": c["confirmed"] / true if true else None,
            }
        )
    return {
        "tiles": used,
        "by_size": by_size,
        "by_region": regions,
        "unsure": unsure,
        "missed_unsized": unsized,
    }


def training_points(manifest: dict, labels: dict[str, TileLabel]) -> list[dict]:
    """Scene positions of confirmed and missed rocks (label 1) and rejected detections (label 0)."""
    pts: list[dict] = []
    for t in manifest["tiles"]:
        lab = labels.get(t["id"])
        if lab is None or not lab.done:
            continue
        r0, c0 = t.get("row", 0), t.get("col", 0)
        for i, rock in enumerate(t["rocks"]):
            v = lab.verdicts.get(i, "rock")
            if v == "unsure":
                continue
            pts.append(
                {"scene": t["scene"], "row": r0 + rock[0], "col": c0 + rock[1], "label": int(v == "rock")}
            )
        for row, col, _ in lab.added:
            pts.append({"scene": t["scene"], "row": r0 + row, "col": c0 + col, "label": 1})
    return pts
