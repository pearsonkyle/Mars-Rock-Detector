"""One model for every rock size: coarse proposals confirmed at full resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rockdetector.classifier import RockClassifier
from rockdetector.confirm import ConfirmParams, apply_confirmation, confirm_scores, confirmed
from rockdetector.injection import inject_rocks, match_recovered, plan_positions
from rockdetector.labels import ImageGeometry

ROOT = Path(__file__).resolve().parents[1]
GEO = ImageGeometry(0.2504, 49.26, 167.32)


@pytest.fixture(scope="module")
def model() -> RockClassifier:
    return RockClassifier.load(ROOT / "models" / "rock_hgb.joblib")


@pytest.fixture(scope="module")
def crop() -> np.ndarray:
    return np.load(ROOT / "tests" / "fixtures" / "PSP_001410_2210_crop320.npy")


def _table(rows, cols, d_m) -> pd.DataFrame:
    return pd.DataFrame({"row": np.asarray(rows, float), "col": np.asarray(cols, float), "diameter_m": d_m})


def test_apply_confirmation_only_judges_big_rocks() -> None:
    df = _table([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1.0, 1.6, 1.6, 2.5, 3.5])
    scores = pd.DataFrame(
        {
            "pmax": [0.2, 0.995, 0.5, 0.6, 0.999],
            "fdet": [0.0, 0.9, 0.9, 0.2, 0.95],
            "edge_w": [9.0, 9.0, 4.0, 1.5, 1.0],
        }
    )
    out = apply_confirmation(df, scores, ConfirmParams(min_diameter_m=1.5, max_diameter_m=3.0))
    # small rock kept untouched; 1.6 m confirmed by the classifier, 2.5 m by its sharp edge;
    # soft, weak 1.6 m dropped; 3.5 m over the cap
    assert out.diameter_m.tolist() == [1.0, 1.6, 2.5]
    assert out.row.tolist() == [1.0, 2.0, 4.0]


def test_apply_confirmation_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        apply_confirmation(
            _table([1], [1], [2.0]), pd.DataFrame({"pmax": [], "fdet": [], "edge_w": []}), ConfirmParams()
        )


def test_confirm_scores_separate_a_planted_rock_from_smooth_shading(model, crop) -> None:
    rng = np.random.default_rng(2)
    pts = plan_positions(crop.shape, 8, 50, 30, np.zeros((0, 2)), 12, rng)
    planted, truth = inject_rocks(
        crop, pts, np.full(len(pts), 2.0), GEO, shadow_factor=0.45, psf_sigma_px=0.8
    )
    rocks = _table(truth.shadow_row, truth.shadow_col, 2.0)
    good = confirm_scores(planted, rocks, model, GEO.scale_m)
    # a broad, soft dark trough: shading, not a shadow
    yy, xx = np.mgrid[: crop.shape[0], : crop.shape[1]]
    trough = (1 - 0.35 * np.exp(-(((xx - 160) / 9.0) ** 2))) * np.median(crop)
    flat = np.clip(trough + rng.normal(0, 1.5, crop.shape), 1, 255).astype(crop.dtype)
    bad = confirm_scores(flat, _table([80, 160, 240], [160, 160, 160], 2.5), model, GEO.scale_m)
    # a shadow too wide for the window is confirmed by its sharp edge, about half the time on rough ground
    assert confirmed(good, ConfirmParams()).mean() >= 0.5
    assert not confirmed(bad, ConfirmParams()).any()


def test_confirm_scores_handle_the_image_edge_and_nodata(model, crop) -> None:
    img = crop.copy()
    img[:, :20] = 0
    out = confirm_scores(img, _table([0.0, 160.0], [5.0, 319.0], 2.0), model, GEO.scale_m)
    assert len(out) == 2
    assert out.pmax.between(0, 1).all() and out.fdet.between(0, 1).all()
    assert (out.edge_w > 0).all()


def test_multiscale_recovers_big_rocks_without_losing_small_ones(model, crop) -> None:
    from rockdetector.pipeline import find_rocks, find_rocks_multiscale

    before = find_rocks_multiscale(crop, model, GEO)
    single_before = find_rocks(crop, model, GEO)
    small = single_before[single_before.diameter_m < 1.5]
    kept_small = before[before.diameter_m < 1.5]
    # no real small rock is removed by a coarse detection on the unplanted image
    assert len(kept_small) >= 0.95 * len(small)
    assert before.diameter_m.max() <= 3.0
    rng = np.random.default_rng(5)
    pts = plan_positions(crop.shape, 30, 44, 30, before[["row", "col"]].to_numpy(float), 12, rng)
    out, truth = inject_rocks(crop, pts, np.full(len(pts), 2.5), GEO, shadow_factor=0.45, psf_sigma_px=0.8)
    single = match_recovered(truth, find_rocks(out, model, GEO), single_before, tol_px=6.0)
    multi = match_recovered(truth, find_rocks_multiscale(out, model, GEO), before, tol_px=6.0)
    assert multi.recovered.mean() > single.recovered.mean()
    assert multi.loc[multi.recovered, "measured_m"].median() == pytest.approx(2.5, rel=0.25)


def test_confirm_scores_do_not_depend_on_tiling(model, crop) -> None:
    from rockdetector.pipeline import find_rocks

    rocks = find_rocks(crop, model, GEO)
    rocks = rocks[rocks.diameter_m >= 1.0]
    whole = confirm_scores(crop, rocks, model, GEO.scale_m, tile=4096)
    tiled = confirm_scores(crop, rocks, model, GEO.scale_m, tile=64)
    np.testing.assert_allclose(tiled.to_numpy(), whole.to_numpy(), rtol=1e-5, atol=1e-5)


def test_confirm_scores_reuse_the_detection_probabilities(model, crop) -> None:
    from rockdetector.pipeline import find_rocks

    prob = np.zeros(crop.shape, dtype=np.uint8)
    rocks = find_rocks(crop, model, GEO, prob_out=prob)
    rocks = rocks[rocks.diameter_m >= 1.0]
    fresh = confirm_scores(crop, rocks, model, GEO.scale_m)
    reused = confirm_scores(crop, rocks, model, GEO.scale_m, prob_map=prob)
    np.testing.assert_allclose(reused.pmax, fresh.pmax, atol=1 / 255)
    np.testing.assert_allclose(reused.fdet, fresh.fdet, atol=0.02)
    np.testing.assert_allclose(reused.edge_w, fresh.edge_w, rtol=1e-6)


def test_confirm_scores_in_parallel_match_serial(model, crop, tmp_path) -> None:
    from rockdetector.pipeline import find_rocks

    np.save(tmp_path / "img.npy", crop)
    img = np.load(tmp_path / "img.npy", mmap_mode="r")
    rocks = find_rocks(crop, model, GEO)
    rocks = rocks[rocks.diameter_m >= 1.0]
    serial = confirm_scores(img, rocks, model, GEO.scale_m, tile=96)
    parallel = confirm_scores(img, rocks, model, GEO.scale_m, tile=96, workers=2)
    np.testing.assert_allclose(parallel.to_numpy(), serial.to_numpy())
