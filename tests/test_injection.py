"""Synthetic rock injection, used to measure how many rocks the detector recovers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rockdetector.injection import inject_rocks, match_recovered, plan_positions, render_rock
from rockdetector.labels import ImageGeometry

ROOT = Path(__file__).resolve().parents[1]


def test_render_rock_casts_shadow_away_from_sun() -> None:
    img = np.full((80, 80), 150.0)
    geo = ImageGeometry(0.25, 45.0, 0.0)  # sun toward +x, shadows toward -x
    out, (sr, sc) = render_rock(
        img, 40.0, 40.0, diameter_m=2.0, geometry=geo, h_over_d=0.5, shadow_factor=0.4
    )
    dark = out < 100
    rows, cols = np.nonzero(dark)
    assert sc < 40 and abs(sr - 40) < 0.5  # shadow centroid on the anti-sun side
    assert cols.max() <= 41  # nothing dark on the sunlit side of the rock centre
    assert np.isclose(out[dark].min(), 60.0, atol=1)  # shadow at 0.4 x background
    width_px = rows.max() - rows.min() + 1
    assert 7 <= width_px <= 9  # 2 m / 0.25 m = 8 px across the sun direction
    length_px = cols.max() - cols.min() + 1
    assert 7 <= length_px <= 9  # shaded half of the rock (4 px) + 1 m / tan 45 deg (4 px)
    assert np.all(out[:, 60:] == 150)  # far field untouched


def test_plan_positions_keeps_spacing_and_avoids_rocks() -> None:
    rng = np.random.default_rng(0)
    avoid = np.array([[50.0, 50.0], [100.0, 120.0]])
    pts = plan_positions((200, 200), 30, min_sep_px=20, margin_px=16, avoid=avoid, avoid_px=10, rng=rng)
    assert len(pts) > 10
    d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    assert d[np.triu_indices(len(pts), 1)].min() >= 20
    assert np.hypot(*(pts[:, None, :] - avoid[None]).transpose(2, 0, 1)).min() >= 10
    assert pts.min() >= 16 and pts.max() <= 200 - 16


def test_match_recovered_ignores_rocks_already_there() -> None:
    truth = pd.DataFrame(
        {"shadow_row": [10.0, 50.0, 90.0], "shadow_col": [10.0, 50.0, 90.0], "diameter_m": [1, 1, 2]}
    )
    before = pd.DataFrame({"row": [90.5], "col": [90.0], "diameter_m": [2.0]})
    after = pd.DataFrame({"row": [10.5, 90.4, 70.0], "col": [9.8, 90.1, 70.0], "diameter_m": [0.9, 2.0, 1.0]})
    m = match_recovered(truth, after, before, tol_px=2.5)
    assert m["recovered"].tolist() == [True, False, False]
    assert m.loc[0, "measured_m"] == pytest.approx(0.9)


def test_real_detector_recovers_planted_boulders() -> None:
    from rockdetector.classifier import RockClassifier
    from rockdetector.pipeline import find_rocks

    img = np.load(ROOT / "tests" / "fixtures" / "PSP_001410_2210_crop320.npy")
    geo = ImageGeometry(0.2504, 49.26, 167.32)
    model = RockClassifier.load(ROOT / "models" / "rock_hgb.joblib")
    before = find_rocks(img, model, geo)
    rng = np.random.default_rng(3)
    avoid = before[["row", "col"]].to_numpy(float)
    pts = plan_positions(img.shape, 40, min_sep_px=28, margin_px=20, avoid=avoid, avoid_px=8, rng=rng)
    out, truth = inject_rocks(img, pts, np.full(len(pts), 1.25), geo, shadow_factor=0.45, psf_sigma_px=0.8)
    after = find_rocks(out, model, geo)
    m = match_recovered(truth, after, before, tol_px=3.0)
    assert m["recovered"].mean() > 0.8
    assert m.loc[m.recovered, "measured_m"].median() == pytest.approx(1.25, rel=0.25)


def test_shadow_factor_estimate_recovers_planted_darkness() -> None:
    from rockdetector.injection import shadow_factor_from_rocks

    rng = np.random.default_rng(2)
    img = (150 + rng.normal(0, 3, (200, 200))).clip(1, 255).astype(np.uint8)
    geo = ImageGeometry(0.25, 50.0, 90.0)
    pts = plan_positions(img.shape, 20, 30, 20, None, 0, rng)
    out, truth = inject_rocks(img, pts, np.full(len(pts), 1.25), geo, shadow_factor=0.4)
    rocks = pd.DataFrame({"row": truth.shadow_row, "col": truth.shadow_col, "diameter_m": truth.diameter_m})
    assert shadow_factor_from_rocks(out, rocks) == pytest.approx(0.4, abs=0.05)
