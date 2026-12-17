"""Patch preprocessing options compared in benchmarks/preprocess_compare.py."""

from __future__ import annotations

import numpy as np
import pytest

from rockdetector.preprocess import PREPROCESSORS, blur_zscore, gradient_features, minmax, rank_normalise

RNG = np.random.default_rng(0)
PATCHES = RNG.uniform(10, 200, size=(20, 121)).astype(np.float32)


@pytest.mark.parametrize("name", sorted(PREPROCESSORS))
def test_every_preprocessor_keeps_one_row_per_patch(name: str) -> None:
    out = PREPROCESSORS[name](PATCHES)
    assert out.shape[0] == len(PATCHES)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("name", [n for n in sorted(PREPROCESSORS) if n != "raw"])
def test_preprocessors_ignore_gain_and_offset(name: str) -> None:
    # 10-bit RDR and 8-bit ORTHO patches differ by a * x + b; features must not
    a = PREPROCESSORS[name](PATCHES)
    b = PREPROCESSORS[name](3.0 * PATCHES + 17.0)
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)


def test_minmax_spans_zero_to_one() -> None:
    out = minmax(PATCHES)
    assert out.min(axis=1) == pytest.approx(np.zeros(len(PATCHES)), abs=1e-6)
    assert out.max(axis=1) == pytest.approx(np.ones(len(PATCHES)), abs=1e-3)


def test_rank_normalise_is_a_per_patch_percentile() -> None:
    out = rank_normalise(PATCHES[:1])
    assert sorted(out[0].tolist()) == pytest.approx(np.linspace(0, 1, 121).tolist())


def test_blur_smooths_a_single_bright_pixel() -> None:
    p = np.zeros((1, 121), dtype=np.float32)
    p[0, 60] = 100.0
    p[0, 0] = 1.0  # avoid a constant patch
    sharp = PREPROCESSORS["zscore"](p)[0].reshape(11, 11)
    soft = blur_zscore(p, sigma=1.0)[0].reshape(11, 11)
    assert soft[5, 5] < sharp[5, 5]
    assert soft[5, 6] > sharp[5, 6]


def test_gradient_features_see_an_edge() -> None:
    flat = np.tile(np.arange(11, dtype=np.float32), (11, 1)).ravel()[None]
    step = np.where(np.arange(121) % 11 < 5, 10.0, 100.0).astype(np.float32)[None]
    f_flat, f_step = gradient_features(flat), gradient_features(step)
    assert f_step[0, 0] > f_flat[0, 0]  # strongest gradient relative to the patch spread
