"""Brain coral rock deficit against latitude, with a slope-matched ratio any run folder can give.

For each scene, rocks of ``--min-d`` metres and more are counted per 1° bin of
100 m slope inside and outside brain coral (areas from analysis_100m/slope_enrichment.csv).
The slope-matched ratio is the brain coral count over the count expected from the
outside density in each bin times the brain coral area in that bin. This is a
lighter version of control_regions.py (slope only, no tile bootstrap), so it can
be run on new scenes and checked against the full method on the survey scenes.

    python benchmarks/latitude_trend.py --runs runs/ runs_north/ --scenes scenes.json \\
        --out benchmarks/results/latitude_trend.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MARS_M_PER_DEG = 3396190.0 * np.pi / 180.0


def slope_matched(rocks: pd.DataFrame, areas: pd.DataFrame, min_d: float) -> dict:
    """Raw and slope-matched brain coral ÷ outside density for rocks >= min_d."""
    r = rocks[(rocks.diameter_m >= min_d) & rocks.slope_deg.notna()]
    edges = np.append(areas.bin_lo_deg.unique(), areas.bin_hi_deg.max())
    out_a = areas[areas.region == "outside"].set_index("bin_lo_deg").terrain_km2
    bc_a = areas[areas.region == "brain_coral"].set_index("bin_lo_deg").terrain_km2
    lo = edges[:-1]
    n = {
        reg: np.histogram(r[r.region == reg].slope_deg, bins=edges)[0].astype(float)
        for reg in ("brain_coral", "outside")
    }
    a_out = out_a.reindex(lo).fillna(0).to_numpy()
    a_bc = bc_a.reindex(lo).fillna(0).to_numpy()
    ok = a_out > 0.05  # outside needs some ground in a bin to give a density
    expected = (n["outside"][ok] / a_out[ok] * a_bc[ok]).sum()
    raw = (n["brain_coral"].sum() / a_bc.sum()) / (n["outside"].sum() / a_out.sum())
    return {
        "raw": float(raw),
        "matched": float(n["brain_coral"][ok].sum() / expected) if expected else None,
        "coverage": float(a_bc[ok].sum() / a_bc.sum()) if a_bc.sum() else None,
        "brain_coral_km2": float(a_bc.sum()),
        "n_brain_coral": int(n["brain_coral"].sum()),
    }


def centre_latitude(meta: dict) -> float:
    """Planetocentric latitude of the image centre from an equirectangular transform (scenes.json)."""
    y0 = meta["image_transform"][5]
    return (y0 - meta["image_shape"][0] * meta["scale_m"] / 2) / MARS_M_PER_DEG


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--lat", required=True, help="JSON of scene -> centre latitude")
    ap.add_argument("--min-d", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lat = json.loads(Path(args.lat).read_text())
    res = {}
    for folder in args.runs:
        for run in sorted(Path(folder).iterdir()):
            a = run / "analysis_100m"
            if not (a / "slope_enrichment.csv").exists():
                continue
            rocks = pd.read_csv(a / "rocks_with_terrain.csv", usecols=["diameter_m", "slope_deg", "region"])
            areas = pd.read_csv(a / "slope_enrichment.csv")
            res[run.name] = {"lat": lat.get(run.name), **slope_matched(rocks, areas, args.min_d)}
            print(run.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[run.name].items()})
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
