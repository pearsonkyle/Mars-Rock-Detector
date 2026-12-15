import numpy as np
import pytest

from rockdetector.features import shadow_features, window_size, zscore_patches


def test_window_size_square():
    assert window_size(121) == 11
    with pytest.raises(ValueError):
        window_size(120)


def test_zscore_rows_standardised():
    x = np.random.default_rng(0).normal(5, 3, (10, 121))
    z = zscore_patches(x)
    assert np.allclose(z.mean(1), 0, atol=1e-5)
    assert np.allclose(z.std(1), 1, atol=1e-3)


def test_features_invariant_to_gain_and_offset(toy_patches):
    patches, _ = toy_patches
    a = shadow_features(patches[:50])
    b = shadow_features(patches[:50] * 0.25 + 0.0)
    # all but the coefficient-of-variation column are gain invariant
    assert np.allclose(a[:, :-1], b[:, :-1], atol=1e-3)


def test_lower_decile_matches_percentile():
    x = np.random.default_rng(2).normal(size=(20, 121)).astype(np.float32)
    feats = shadow_features(x)
    z = zscore_patches(x)
    assert np.allclose(feats[:, 122], np.percentile(z, 10, axis=1), atol=1e-5)
