"""Terrain-matched comparison of rock density between regions."""

from __future__ import annotations

import numpy as np
import pytest

from rockdetector.controls import matched_ratio, scene_consistency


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
