"""Plant synthetic rocks in real images to measure what the detector recovers.

Brain coral is rougher than the ground around it, and a rough background can
hide small shadows. Planting the same synthetic rocks inside and outside the
brain coral mask, then running the unchanged detector, measures recovery on
each kind of ground, so a density ratio can be corrected for it.

A rock is drawn as seen from above: a disc of diameter D whose sunward half
is lit and whose far half, together with the ground behind it out to
h / tan(incidence), is in shadow. Shadow pixels are the original pixels
times ``shadow_factor``, so the planted shadow keeps the texture under it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import ndimage

from .labels import ImageGeometry

SUPERSAMPLE = 4


def render_rock(
    image: np.ndarray,
    row: float,
    col: float,
    diameter_m: float,
    geometry: ImageGeometry,
    h_over_d: float = 0.5,
    shadow_factor: float = 0.4,
    lit_gain: float = 1.15,
    psf_sigma_px: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Return a float copy of ``image`` with one rock drawn, and the shadow centroid (row, col)."""
    out = np.asarray(image, dtype=np.float64).copy()
    s = geometry.scale_m
    r = diameter_m / 2 / s
    length = h_over_d * diameter_m / math.tan(math.radians(geometry.incidence_deg)) / s
    dr, dc = geometry.shadow_direction
    reach = r + length + 2 + 3 * psf_sigma_px
    r0, r1 = int(math.floor(row - reach)), int(math.ceil(row + reach)) + 1
    c0, c1 = int(math.floor(col - reach)), int(math.ceil(col + reach)) + 1
    r0, c0 = max(r0, 0), max(c0, 0)
    r1, c1 = min(r1, out.shape[0]), min(c1, out.shape[1])
    k = SUPERSAMPLE
    yy, xx = np.mgrid[r0 : r1 : 1 / k, c0 : c1 : 1 / k]
    y, x = yy + 0.5 / k - row, xx + 0.5 / k - col  # sub-pixel centres relative to the rock
    along = y * dr + x * dc  # distance along the shadow direction
    across = -y * dc + x * dr
    in_disc = y * y + x * x <= r * r
    # cast shadow: ground the disc covers when slid up to ``length`` along the shadow direction
    t = np.clip(along, 0, length)
    swept = (along - t) ** 2 + across**2 <= r * r
    dark = (swept & (along >= 0)) | (in_disc & (along >= 0))
    lit = in_disc & (along < 0)
    h, w = r1 - r0, c1 - c0
    a_dark = dark.reshape(h, k, w, k).mean(axis=(1, 3))
    a_lit = lit.reshape(h, k, w, k).mean(axis=(1, 3))
    if psf_sigma_px > 0:
        # the camera blurs a rock as it blurs everything else in the scene
        a_dark = ndimage.gaussian_filter(a_dark, psf_sigma_px, mode="constant")
        a_lit = ndimage.gaussian_filter(a_lit, psf_sigma_px, mode="constant")
    patch = out[r0:r1, c0:c1]
    patch *= 1 - a_dark * (1 - shadow_factor)
    patch *= 1 + a_lit * (lit_gain - 1)
    wsum = dark.sum()
    centroid = (float(yy[dark].mean() + 0.5 / k), float(xx[dark].mean() + 0.5 / k)) if wsum else (row, col)
    return out, centroid


def plan_positions(
    shape: tuple[int, int],
    n: int,
    min_sep_px: float,
    margin_px: int,
    avoid: np.ndarray | None,
    avoid_px: float,
    rng: np.random.Generator,
    tries: int = 50,
) -> np.ndarray:
    """Up to ``n`` (row, col) points at least ``min_sep_px`` apart and ``avoid_px`` from ``avoid``."""
    pts: list[np.ndarray] = []
    av = np.asarray(avoid, dtype=float).reshape(-1, 2) if avoid is not None else np.empty((0, 2))
    for _ in range(n * tries):
        if len(pts) >= n:
            break
        p = rng.uniform([margin_px, margin_px], [shape[0] - margin_px, shape[1] - margin_px])
        if pts and np.min(np.hypot(*(np.array(pts) - p).T)) < min_sep_px:
            continue
        if len(av) and np.min(np.hypot(*(av - p).T)) < avoid_px:
            continue
        pts.append(p)
    return np.array(pts).reshape(-1, 2)


def inject_rocks(
    image: np.ndarray,
    positions: np.ndarray,
    diameters_m: np.ndarray,
    geometry: ImageGeometry,
    h_over_d: float = 0.5,
    shadow_factor: float = 0.4,
    psf_sigma_px: float = 0.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Image (same dtype, clipped) with rocks drawn at ``positions``, and their truth table."""
    out = np.asarray(image, dtype=np.float64)
    rows = []
    for (r, c), d in zip(positions, diameters_m):
        out, (sr, sc) = render_rock(
            out, r, c, float(d), geometry, h_over_d, shadow_factor, psf_sigma_px=psf_sigma_px
        )
        rows.append({"row": r, "col": c, "shadow_row": sr, "shadow_col": sc, "diameter_m": float(d)})
    dtype = np.asarray(image).dtype
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        # keep planted pixels off the no-data value 0
        out = np.clip(np.rint(out), max(info.min, 1), info.max).astype(dtype)
        out[np.asarray(image) == 0] = 0
    return out, pd.DataFrame(rows)


def match_recovered(
    truth: pd.DataFrame, after: pd.DataFrame, before: pd.DataFrame, tol_px: float
) -> pd.DataFrame:
    """Which planted rocks were found: a new detection within ``tol_px`` of the planted shadow.

    Detections within ``tol_px`` of one that was already there before planting
    are not counted, so a real rock next to a planted one is not a recovery.
    """
    out = truth.copy()
    out["recovered"] = False
    out["measured_m"] = np.nan
    if after.empty:
        return out
    a = after[["row", "col"]].to_numpy(float)
    if not before.empty:
        b = before[["row", "col"]].to_numpy(float)
        d_old = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]).min(axis=1)
        keep = d_old > tol_px
        a, sizes = a[keep], after["diameter_m"].to_numpy(float)[keep]
    else:
        sizes = after["diameter_m"].to_numpy(float)
    if not len(a):
        return out
    t = truth[["shadow_row", "shadow_col"]].to_numpy(float)
    d = np.hypot(t[:, None, 0] - a[None, :, 0], t[:, None, 1] - a[None, :, 1])
    j = d.argmin(axis=1)
    hit = d[np.arange(len(t)), j] <= tol_px
    out.loc[hit, "recovered"] = True
    out.loc[hit, "measured_m"] = sizes[j[hit]]
    return out


def shadow_factor_from_rocks(
    image: np.ndarray, rocks: pd.DataFrame, d_range: tuple[float, float] = (1.0, 1.75), box_px: int = 31
) -> float:
    """Median darkest-shadow / surrounding-ground brightness of detected rocks in ``d_range``.

    Used to plant rocks as dark as the scene's real ones. Rocks of 1 to
    1.75 m are large enough for a full-depth shadow pixel and small enough
    to be found reliably.
    """
    img = np.asarray(image, dtype=np.float64)
    sel = rocks[(rocks.diameter_m >= d_range[0]) & (rocks.diameter_m <= d_range[1])]
    half, ratios = box_px // 2, []
    for r, c in zip(sel["row"].to_numpy(), sel["col"].to_numpy()):
        ri, ci = int(round(r)), int(round(c))
        if ri - half < 0 or ci - half < 0 or ri + half >= img.shape[0] or ci + half >= img.shape[1]:
            continue
        core = img[ri - 2 : ri + 3, ci - 2 : ci + 3]
        ground = np.median(img[ri - half : ri + half + 1, ci - half : ci + half + 1])
        if ground > 0 and core.min() > 0:
            ratios.append(core.min() / ground)
    return float(np.median(ratios)) if ratios else float("nan")
