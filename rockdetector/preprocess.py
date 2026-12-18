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


def original_zscore(patches: np.ndarray, offset: float = 1.0) -> np.ndarray:
    """The first classifier's scaling (trainer.py on main): ``(x - mean) / (offset + std)``.

    The offset damps windows whose spread is only a few DN, so faint, noisy
    windows keep small values while real shadows keep near-unit ones. That
    makes the result depend on the product's DN scale: 1 DN is a larger share
    of an 8-bit ORTHO window's spread than of a 10-bit RDR one.
    """
    x = np.asarray(patches, dtype=np.float32)
    return (x - x.mean(axis=1, keepdims=True)) / (offset + x.std(axis=1, keepdims=True))


def original_shadow(patches: np.ndarray) -> np.ndarray:
    """Original-scaled pixels followed by the production shadow summary columns."""
    x = np.asarray(patches, dtype=np.float32)
    return np.hstack([original_zscore(x), shadow_features(x)[:, x.shape[1] :]])


def centre_crop(patches: np.ndarray, ws: int) -> np.ndarray:
    """Cut the central ``ws`` x ``ws`` window from flattened square patches."""
    x = np.asarray(patches)
    full = window_size(x.shape[1])
    if ws < 5 or ws % 2 == 0 or ws > full:
        raise ValueError(f"window must be odd, at least 5 and at most {full} px; got {ws}")
    lo = (full - ws) // 2
    return x.reshape(len(x), full, full)[:, lo : lo + ws, lo : lo + ws].reshape(len(x), -1)


SCALE_DEPENDENT = frozenset({"raw", "original_zscore", "original_shadow", "original_shadow_9px"})

PREPROCESSORS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": raw,
    "zscore": zscore_patches,
    "minmax": minmax,
    "rank": rank_normalise,
    "blur_zscore": blur_zscore,
    "shadow_features": shadow_features,
    "shadow_features+gradients": lambda p: np.hstack([shadow_features(p), gradient_features(p)]),
    "original_zscore": original_zscore,
    "original_shadow": original_shadow,
    "shadow_features_9px": lambda p: shadow_features(centre_crop(p, 9)),
    "shadow_features_7px": lambda p: shadow_features(centre_crop(p, 7)),
    "original_shadow_9px": lambda p: original_shadow(centre_crop(p, 9)),
    "blur_shadow_features": lambda p: shadow_features(
        ndimage.gaussian_filter(_cube(p), sigma=(0, 0.7, 0.7), mode="nearest").reshape(len(p), -1)
    ),
}
