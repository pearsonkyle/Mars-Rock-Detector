"""Patch preprocessing options for comparison with the classifier's own features.

Each function maps flattened square patches (n, w*w) to a feature matrix.
All but ``raw`` are unchanged by an affine change of brightness, so a model
trained on 10-bit RDR patches still works on 8-bit ORTHO products.
:func:`rockdetector.features.shadow_features` is the production choice;
benchmarks/preprocess_compare.py scores these against it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from .features import EPS, shadow_features, window_size, zscore_patches


def _cube(patches: np.ndarray) -> np.ndarray:
    x = np.asarray(patches, dtype=np.float32)
    ws = window_size(x.shape[1])
    return x.reshape(len(x), ws, ws)


def raw(patches: np.ndarray) -> np.ndarray:
    """Pixel values as stored (depends on the product's gain and bit depth)."""
    return np.asarray(patches, dtype=np.float32)


def minmax(patches: np.ndarray) -> np.ndarray:
    """Each patch stretched to 0..1."""
    x = np.asarray(patches, dtype=np.float32)
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return (x - lo) / (hi - lo + EPS)


def rank_normalise(patches: np.ndarray) -> np.ndarray:
    """Each pixel's rank within its patch, 0..1 (histogram equalisation per patch)."""
    x = np.asarray(patches, dtype=np.float32)
    ranks = np.argsort(np.argsort(x, axis=1, kind="stable"), axis=1, kind="stable")
    return (ranks / (x.shape[1] - 1)).astype(np.float32)


def blur_zscore(patches: np.ndarray, sigma: float = 0.7) -> np.ndarray:
    """Light Gaussian smoothing (noise suppression), then z-score."""
    cube = ndimage.gaussian_filter(_cube(patches), sigma=(0, sigma, sigma), mode="nearest")
    return zscore_patches(cube.reshape(len(cube), -1))


def gradient_features(patches: np.ndarray) -> np.ndarray:
    """Edge summary: max, mean and spread of the gradient magnitude, and mean x and y gradients.

    All are divided by the patch standard deviation.
    """
    cube = _cube(patches)
    std = cube.reshape(len(cube), -1).std(axis=1) + EPS
    gy, gx = np.gradient(cube, axis=(1, 2))
    mag = np.hypot(gx, gy).reshape(len(cube), -1) / std[:, None]
    return np.column_stack(
        [
            mag.max(axis=1),
            mag.mean(axis=1),
            mag.std(axis=1),
            gx.reshape(len(cube), -1).mean(axis=1) / std,
            gy.reshape(len(cube), -1).mean(axis=1) / std,
        ]
    ).astype(np.float32)


PREPROCESSORS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": raw,
    "zscore": zscore_patches,
    "minmax": minmax,
    "rank": rank_normalise,
    "blur_zscore": blur_zscore,
    "shadow_features": shadow_features,
    "shadow_features+gradients": lambda p: np.hstack([shadow_features(p), gradient_features(p)]),
    "blur_shadow_features": lambda p: shadow_features(
        ndimage.gaussian_filter(_cube(p), sigma=(0, 0.7, 0.7), mode="nearest").reshape(len(p), -1)
    ),
}
