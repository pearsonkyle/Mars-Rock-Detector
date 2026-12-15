"""Patch normalisation and feature extraction.

Every feature here is invariant to an affine change of brightness
(``a * x + b`` with ``a > 0``), so a model trained on 10-bit RDR patches
works on 8-bit ORTHO products without retraining.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-3


def window_size(n_features: int) -> int:
    """Return the side length of a square window with ``n_features`` pixels."""
    ws = int(round(np.sqrt(n_features)))
    if ws * ws != n_features:
        raise ValueError(f"{n_features} is not a square number of pixels")
    return ws


def zscore_patches(patches: np.ndarray) -> np.ndarray:
    """Standardise each flattened patch to zero mean and unit variance."""
    x = np.asarray(patches, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("patches must be a 2D array of flattened windows")
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / (std + EPS)


def _lower_decile(z: np.ndarray) -> np.ndarray:
    """10th percentile of each row; uses a partial sort when it is exact."""
    pos = 0.1 * (z.shape[1] - 1)
    k = int(pos)
    if pos == k:
        return np.partition(z, k, axis=1)[:, k]
    return np.percentile(z, 10, axis=1)


def shadow_features(patches: np.ndarray) -> np.ndarray:
    """Return z-scored pixels plus summary features that describe a shadow.

    Extra columns: patch minimum, 10th percentile, mean and minimum of the
    central 5x5 block, mean absolute x and y gradients, the offset of the
    darkest pixel from the centre, and the coefficient of variation
    (std / mean), which measures contrast without depending on gain.
    """
    x = np.asarray(patches, dtype=np.float32)
    n, npix = x.shape
    ws = window_size(npix)
    z = zscore_patches(x)
    cube = z.reshape(n, ws, ws)
    half = ws // 2
    lo, hi = max(half - 2, 0), min(half + 3, ws)
    centre = cube[:, lo:hi, lo:hi].reshape(n, -1)
    gy, gx = np.gradient(cube, axis=(1, 2))
    argmin = z.argmin(axis=1)
    dy = argmin // ws - half
    dx = argmin % ws - half
    mean = x.mean(axis=1)
    cv = x.std(axis=1) / (np.abs(mean) + EPS)
    extra = np.column_stack(
        [
            z.min(axis=1),
            _lower_decile(z),
            centre.mean(axis=1),
            centre.min(axis=1),
            np.abs(gx).mean(axis=(1, 2)),
            np.abs(gy).mean(axis=(1, 2)),
            dx,
            dy,
            cv,
        ]
    ).astype(np.float32)
    return np.hstack([z, extra])
