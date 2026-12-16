"""Multi-resolution detection: large rocks from downsampled copies of the image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rockdetector.injection import inject_rocks, match_recovered, plan_positions
from rockdetector.labels import ImageGeometry
from rockdetector.pipeline import downsample, merge_levels

ROOT = Path(__file__).resolve().parents[1]


def test_downsample_block_mean_and_nodata() -> None:
    img = np.arange(64, dtype=np.uint8).reshape(8, 8) + 1
    img[0, 0] = 0
    out = downsample(img, 2)
    assert out.shape == (4, 4)
    assert out[0, 0] == 0  # a block touching no-data is no-data
    assert out[1, 1] == round(img[2:4, 2:4].mean())
    assert downsample(img, 2, chunk_rows=2).tolist() == out.tolist()


def _rocks(rows, cols, d_m):
    n = len(rows)
    return pd.DataFrame({"row": rows, "col": cols, "diameter_m": d_m, "area_px": np.ones(n)})


def test_merge_keeps_each_level_in_its_size_band_and_drops_fragments() -> None:
    scale = 0.25
    full = _rocks([10.0, 100.0, 104.0, 300.0], [10.0, 100.0, 101.0, 300.0], [1.0, 1.2, 1.3, 2.5])
    half = _rocks([10.5, 101.0, 200.0], [10.5, 100.5, 200.0], [1.0, 3.0, 2.2])
    out = merge_levels({1: full, 2: half}, scale, edges_px=(7.0,))
    got = sorted(zip(out.row.round(1), out.diameter_m, out.level))
    # full-res: 1 m rock kept; 1.2 and 1.3 m fragments sit inside the 3 m half-res rock; 2.5 m is out of band
    # half-res: 1 m rock is out of its band; 3 m and 2.2 m kept
    assert got == [(10.0, 1.0, 1), (101.0, 3.0, 2), (200.0, 2.2, 2)]


def test_pyramid_measures_big_rocks_at_their_size() -> None:
    from rockdetector.classifier import RockClassifier
    from rockdetector.pipeline import find_rocks, find_rocks_pyramid

    img = np.load(ROOT / "tests" / "fixtures" / "PSP_001410_2210_crop320.npy")
    geo = ImageGeometry(0.2504, 49.26, 167.32)
    model = RockClassifier.load(ROOT / "models" / "rock_hgb.joblib")
    before = find_rocks_pyramid(img, model, geo)
    rng = np.random.default_rng(5)
    pts = plan_positions(img.shape, 30, 44, 30, before[["row", "col"]].to_numpy(float), 12, rng)
    out, truth = inject_rocks(img, pts, np.full(len(pts), 2.5), geo, shadow_factor=0.45, psf_sigma_px=0.8)
    single = match_recovered(truth, find_rocks(out, model, geo), find_rocks(img, model, geo), tol_px=6.0)
    multi = match_recovered(truth, find_rocks_pyramid(out, model, geo), before, tol_px=6.0)
    assert multi.recovered.mean() > single.recovered.mean()
    assert multi.loc[multi.recovered, "measured_m"].median() == pytest.approx(2.5, rel=0.25)
