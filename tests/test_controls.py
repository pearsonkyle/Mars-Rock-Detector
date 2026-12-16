"""Terrain-matched comparison of rock density between regions."""

from __future__ import annotations

import numpy as np
import pytest

from rockdetector.controls import (
    bootstrap_matched_ratio,
    matched_ratio,
    random_patch_null,
    scene_consistency,
)


def test_same_density_per_terrain_gives_one() -> None:
    # Brain coral sits mostly on bin 0, outside mostly on bin 1, but density per bin is identical.
    area_in = np.array([9.0, 1.0])
    area_out = np.array([1.0, 9.0])
    dens = np.array([100.0, 300.0])
    r = matched_ratio(area_in * dens, area_in, area_out * dens, area_out)
    assert r["ratio"] == pytest.approx(1.0)
    raw = (area_in * dens).sum() / area_in.sum() / ((area_out * dens).sum() / area_out.sum())
    assert raw < 0.5  # the unmatched ratio is fooled by the terrain mix


def test_half_density_everywhere_gives_half() -> None:
    area = np.array([2.0, 3.0, 5.0])
    r = matched_ratio(np.array([50.0, 75.0, 125.0]), area, np.array([100.0, 150.0, 250.0]), area)
    assert r["ratio"] == pytest.approx(0.5)
    assert r["coverage"] == pytest.approx(1.0)


def test_bins_without_enough_outside_ground_are_dropped() -> None:
    r = matched_ratio(
        np.array([10.0, 10.0]),
        np.array([1.0, 1.0]),
        np.array([10.0, 0.0]),
        np.array([1.0, 0.0]),
        min_area=0.5,
    )
    assert r["coverage"] == pytest.approx(0.5)
    assert r["ratio"] == pytest.approx(1.0)


def test_error_is_poisson() -> None:
    r = matched_ratio(np.array([400.0]), np.array([1.0]), np.array([400.0]), np.array([1.0]))
    assert r["ratio_err"] == pytest.approx(np.sqrt(1 / 400 + 1 / 400), rel=1e-6)


def test_scene_consistency_flags_a_shared_deficit() -> None:
    r = scene_consistency([0.5, 0.6, 0.45, 0.7, 0.55, 0.5, 0.65, 0.4, 0.6, 1.05])
    assert r["n"] == 10
    assert r["n_below_one"] == 9
    assert r["sign_p"] == pytest.approx(11 / 512)  # two-sided binomial, 9 of 10
    assert r["geo_mean"] == pytest.approx(
        float(np.exp(np.mean(np.log([0.5, 0.6, 0.45, 0.7, 0.55, 0.5, 0.65, 0.4, 0.6, 1.05]))))
    )
    assert r["ci_low"] < r["geo_mean"] < r["ci_high"] < 1
    assert r["t_p"] < 0.001


def test_scene_consistency_ignores_missing_and_finds_no_effect() -> None:
    r = scene_consistency([0.9, 1.1, float("nan"), 1.0, 0.95, 1.05])
    assert r["n"] == 5
    assert r["sign_p"] > 0.5
    assert r["ci_low"] < 1 < r["ci_high"]


def _poisson_tiles(rng: np.random.Generator, n_tiles: int, dens: np.ndarray, share_in: float):
    """Tiles x terrain bins; each tile is split between inside and outside."""
    area = rng.uniform(0.5, 1.5, (n_tiles, dens.size))
    split = rng.uniform(0, 2 * share_in, (n_tiles, 1)).clip(0, 1)
    a_in, a_out = area * split, area * (1 - split)
    return rng.poisson(a_in * dens), a_in, rng.poisson(a_out * dens), a_out


def test_bootstrap_interval_covers_true_ratio() -> None:
    rng = np.random.default_rng(1)
    dens = np.array([200.0, 600.0, 1500.0])
    n_in, a_in, n_out, a_out = _poisson_tiles(rng, 60, dens, 0.3)
    n_in = rng.binomial(n_in, 0.7)  # brain coral keeps 70% of the rocks
    draws = bootstrap_matched_ratio(n_in, a_in, n_out, a_out, reps=400, seed=2)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    assert draws.shape == (400,)
    assert lo < 0.7 < hi
    assert hi < 0.8


def test_bootstrap_is_reproducible() -> None:
    rng = np.random.default_rng(3)
    t = _poisson_tiles(rng, 20, np.array([100.0, 300.0]), 0.5)
    a = bootstrap_matched_ratio(*t, reps=50, seed=7)
    b = bootstrap_matched_ratio(*t, reps=50, seed=7)
    np.testing.assert_array_equal(a, b)


def test_random_patch_null_centres_on_one() -> None:
    rng = np.random.default_rng(4)
    dens = np.array([300.0, 900.0])
    area = rng.uniform(0.5, 1.5, (80, 2))
    n = rng.poisson(area * dens)
    null = random_patch_null(n, area, share=0.3, reps=300, seed=5)
    assert null.shape == (300,)
    assert 0.95 < np.median(null) < 1.05
    lo, hi = np.percentile(null, [2.5, 97.5])
    assert lo < 1 < hi


def test_contiguous_null_is_wider_on_a_density_gradient() -> None:
    # density rises along track, so whole strips differ more than scattered tiles do
    rng = np.random.default_rng(6)
    rows, cols = 40, 4
    trend = np.repeat(np.linspace(300, 900, rows), cols)[:, None]
    area = np.ones((rows * cols, 1))
    n = rng.poisson(area * trend)
    scattered = random_patch_null(n, area, share=0.3, reps=300, seed=1)
    strips = random_patch_null(n, area, share=0.3, reps=300, seed=1, ncols=cols)
    assert np.ptp(np.percentile(strips, [2.5, 97.5])) > 2 * np.ptp(np.percentile(scattered, [2.5, 97.5]))
