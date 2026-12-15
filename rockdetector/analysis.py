"""Compare rock populations inside and outside brain coral terrain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from affine import Affine
from scipy import ndimage, optimize, stats

REGIONS = ("brain_coral", "outside")


def resample_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour index arrays that map ``shape`` onto ``mask``."""
    mh, mw = mask.shape
    rows = np.minimum((np.arange(shape[0]) * mh) // shape[0], mh - 1)
    cols = np.minimum((np.arange(shape[1]) * mw) // shape[1], mw - 1)
    return np.asarray(mask)[np.ix_(rows, cols)]


def mask_at(mask: np.ndarray, image_shape: tuple[int, int], rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Value of a low-resolution mask at full-resolution pixel positions."""
    mh, mw = mask.shape
    r = np.clip((np.floor(rows).astype(np.int64) * mh) // image_shape[0], 0, mh - 1)
    c = np.clip((np.floor(cols).astype(np.int64) * mw) // image_shape[1], 0, mw - 1)
    return np.asarray(mask)[r, c]


def valid_area_by_region(
    image: np.ndarray, brain_mask: np.ndarray, scale_m: float, nodata: float = 0, chunk: int = 2048
) -> dict[str, float]:
    """Imaged area in km² inside and outside the brain coral mask."""
    h, w = image.shape
    mh, mw = brain_mask.shape
    col_idx = np.minimum((np.arange(w) * mw) // w, mw - 1)
    counts = {"brain_coral": 0, "outside": 0}
    for r0 in range(0, h, chunk):
        block = np.asarray(image[r0 : r0 + chunk]) != nodata
        row_idx = np.minimum((np.arange(r0, r0 + block.shape[0]) * mh) // h, mh - 1)
        region = np.asarray(brain_mask)[np.ix_(row_idx, col_idx)] > 0
        counts["brain_coral"] += int(np.count_nonzero(block & region))
        counts["outside"] += int(np.count_nonzero(block & ~region))
    px_km2 = (scale_m * scale_m) / 1e6
    return {k: v * px_km2 for k, v in counts.items()}


@dataclass(frozen=True)
class TerrainMaps:
    """Detrended elevation and local slope on the DEM grid."""

    relative_elevation: np.ndarray
    slope_deg: np.ndarray
    transform: Affine
    resolution_m: float


def _box_moment(values: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Sum over a box of ``values * x**i * y**j``, where ``px``/``py`` are the 1-D weights."""
    out = ndimage.correlate1d(values, px, axis=1, mode="constant")
    return ndimage.correlate1d(out, py, axis=0, mode="constant")


def terrain_maps(
    dem: np.ndarray,
    transform: Affine,
    box_m: float = 100.0,
    nodata: float | None = None,
    block_rows: int | None = None,
) -> TerrainMaps:
    """Relative elevation and slope from a least-squares plane in a moving box.

    The plane z = a + b x + c y is fitted to the valid cells of each box
    (weighted least squares with weight 1 for valid and 0 for missing cells),
    so boxes that reach a gap or the DEM's edge are fitted on what they hold.
    Relative elevation is z minus the plane at the centre (a); slope is
    atan(|(b, c)|). Elevations are taken about the DEM's median first so the
    sums stay well conditioned at Martian elevations (-4 km and below).
    Boxes with fewer than 90% valid cells are left out (NaN).
    """
    z = np.asarray(dem, dtype=np.float64).copy()
    if nodata is not None:
        z[z == nodata] = np.nan
    z[z < -1e6] = np.nan
    res = abs(transform.a)
    size = max(3, int(round(box_m / res)) | 1)
    half = size // 2
    z0 = float(np.nanmedian(z)) if np.isfinite(z).any() else 0.0
    h, w = z.shape
    rel = np.full((h, w), np.nan, dtype=np.float32)
    slope = np.full((h, w), np.nan, dtype=np.float32)
    # rows in blocks (with a halo of half a box) so memory stays bounded on full HiRISE DTMs
    rows = block_rows or max(64, int(2_000_000 // max(w, 1)))
    for r0 in range(0, h, rows):
        lo, hi = max(0, r0 - half), min(h, r0 + rows + half)
        r_blk, s_blk = _plane_fit(z[lo:hi] - z0, size)
        keep = slice(r0 - lo, r0 - lo + min(rows, h - r0))
        rel[r0 : r0 + rows] = r_blk[keep]
        slope[r0 : r0 + rows] = s_blk[keep] / res
    slope = np.degrees(np.arctan(slope)).astype(np.float32)
    return TerrainMaps(rel, slope, transform, res)


def _plane_fit(z: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Relative elevation and gradient magnitude (per pixel) of a box plane fit on one block."""
    valid = np.isfinite(z)
    wgt = valid.astype(np.float64)
    zf = np.where(valid, z, 0.0)
    half = size // 2
    one = np.ones(size)
    ramp = np.arange(-half, half + 1, dtype=np.float64)
    # moments of the box: x along columns, y along rows (pixel units, centred on the pixel)
    n = _box_moment(wgt, one, one)
    sx = _box_moment(wgt, ramp, one)
    sy = _box_moment(wgt, one, ramp)
    sxx = _box_moment(wgt, ramp**2, one)
    syy = _box_moment(wgt, one, ramp**2)
    sxy = _box_moment(wgt, ramp, ramp)
    sz = _box_moment(zf, one, one)
    sxz = _box_moment(zf, ramp, one)
    syz = _box_moment(zf, one, ramp)
    m = np.stack(
        [np.stack([n, sx, sy], -1), np.stack([sx, sxx, sxy], -1), np.stack([sy, sxy, syy], -1)], -2
    )
    rhs = np.stack([sz, sxz, syz], -1)
    poor = (~valid) | (n < 0.9 * size * size)
    m[poor] = np.eye(3)
    rhs[poor] = 0.0
    a, b, c = np.moveaxis(np.linalg.solve(m, rhs[..., None])[..., 0], -1, 0)
    rel = zf - a
    grad = np.hypot(b, c)
    rel[poor] = np.nan
    grad[poor] = np.nan
    return rel.astype(np.float32), grad


def sample_terrain(
    maps: TerrainMaps, image_transform: Affine, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Relative elevation and slope at image pixel positions (georeferenced)."""
    xs, ys = image_transform @ (np.asarray(cols) + 0.5, np.asarray(rows) + 0.5)
    dc, dr = ~maps.transform @ (xs, ys)
    dr = np.floor(dr).astype(np.int64)
    dc = np.floor(dc).astype(np.int64)
    h, w = maps.relative_elevation.shape
    ok = (dr >= 0) & (dr < h) & (dc >= 0) & (dc < w)
    rel = np.full(len(dr), np.nan, dtype=np.float32)
    slope = np.full(len(dr), np.nan, dtype=np.float32)
    rel[ok] = maps.relative_elevation[dr[ok], dc[ok]]
    slope[ok] = maps.slope_deg[dr[ok], dc[ok]]
    return rel, slope


def terrain_region_grid(
    maps: TerrainMaps,
    image_transform: Affine,
    image_shape: tuple[int, int],
    brain_mask: np.ndarray,
    image_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Region code for every DEM cell: 1 brain coral, 0 outside, -1 not imaged."""
    h, w = maps.relative_elevation.shape
    rr, cc = np.mgrid[0:h, 0:w]
    xs, ys = maps.transform @ (cc + 0.5, rr + 0.5)
    ic, ir = ~image_transform @ (xs, ys)
    inside = (ir >= 0) & (ir < image_shape[0]) & (ic >= 0) & (ic < image_shape[1])
    code = np.full((h, w), -1, dtype=np.int8)
    bc = mask_at(brain_mask, image_shape, ir[inside], ic[inside]) > 0
    code[inside] = bc.astype(np.int8)
    if image_valid is not None:
        ok = mask_at(image_valid, image_shape, ir[inside], ic[inside]) > 0
        sub = code[inside]
        sub[~ok] = -1
        code[inside] = sub
    code[~np.isfinite(maps.relative_elevation)] = -1
    return code


def golombek_cfa(diameter_m: np.ndarray, k: float) -> np.ndarray:
    """Golombek & Rapp (1997) cumulative fractional area model."""
    q = 1.79 + 0.152 / k
    return k * np.exp(-q * np.asarray(diameter_m))


def cumulative_fractional_area(diameters_m: np.ndarray, area_m2: float, grid_m: np.ndarray) -> np.ndarray:
    """Fraction of ``area_m2`` covered by rocks at least each diameter in ``grid_m``."""
    d = np.sort(np.asarray(diameters_m, dtype=np.float64))
    rock_area = np.pi * d**2 / 4.0
    tail = np.cumsum(rock_area[::-1])[::-1]
    idx = np.searchsorted(d, grid_m, side="left")
    out = np.zeros(len(grid_m))
    has = idx < len(d)
    out[has] = tail[idx[has]] / area_m2
    return out


def fit_golombek_k(grid_m: np.ndarray, cfa: np.ndarray) -> float:
    """Rock abundance k that best fits a measured CFA curve (log space)."""
    ok = cfa > 0
    if ok.sum() < 2:
        return float("nan")

    def loss(log_k: float) -> float:
        return float(np.sum((np.log(golombek_cfa(grid_m[ok], np.exp(log_k))) - np.log(cfa[ok])) ** 2))

    res = optimize.minimize_scalar(loss, bounds=(np.log(1e-4), np.log(0.5)), method="bounded")
    return float(np.exp(res.x))


def size_frequency_table(
    rocks: pd.DataFrame,
    areas_km2: dict[str, float],
    min_diameter_m: float,
    step_m: float = 0.25,
    max_diameter_m: float = 6.0,
) -> pd.DataFrame:
    """Cumulative and incremental rock counts per km² by diameter, per region."""
    edges = np.arange(min_diameter_m, max_diameter_m + step_m, step_m)
    rows = []
    for region in REGIONS:
        area = areas_km2.get(region, 0.0)
        if area <= 0:
            continue
        d = rocks.loc[rocks["region"] == region, "diameter_m"].to_numpy()
        d = np.sort(d[d >= min_diameter_m])
        counts, _ = np.histogram(d, edges)
        cum = len(d) - np.searchsorted(d, edges[:-1], side="left")
        for lo, hi, n, c in zip(edges[:-1], edges[1:], counts, cum):
            rows.append(
                {
                    "region": region,
                    "d_lo_m": lo,
                    "d_hi_m": hi,
                    "n": int(n),
                    "n_per_km2": n / area,
                    "cum_n_per_km2": c / area,
                    "cum_err": np.sqrt(c) / area,
                }
            )
    return pd.DataFrame(rows)


def region_summary(
    rocks: pd.DataFrame,
    areas_km2: dict[str, float],
    min_diameter_m: float = 1.5,
    fit_range_m: tuple[float, float] = (1.5, 4.0),
) -> pd.DataFrame:
    """Counts, density, sizes and Golombek k for each region."""
    grid = np.linspace(fit_range_m[0], fit_range_m[1], 11)
    rows = []
    for region in REGIONS:
        sel = rocks[(rocks["region"] == region) & (rocks["diameter_m"] >= min_diameter_m)]
        area = areas_km2.get(region, 0.0)
        if area <= 0:
            continue
        cfa = cumulative_fractional_area(sel["diameter_m"].to_numpy(), area * 1e6, grid)
        rows.append(
            {
                "region": region,
                "area_km2": area,
                "n_rocks": len(sel),
                "density_per_km2": len(sel) / area,
                "median_diameter_m": float(sel["diameter_m"].median()) if len(sel) else np.nan,
                "median_height_m": float(sel["height_m"].median()) if len(sel) else np.nan,
                "min_diameter_m": min_diameter_m,
                "n_ge_1m_per_km2": float((sel["diameter_m"] >= 1.0).sum() / area),
                "n_ge_2m_per_km2": float((sel["diameter_m"] >= 2.0).sum() / area),
                "cfa_at_min_d": float(cfa[0]),
                "golombek_k": fit_golombek_k(grid, cfa),
            }
        )
    return pd.DataFrame(rows)


def elevation_enrichment(
    rocks: pd.DataFrame,
    maps: TerrainMaps,
    region_grid: np.ndarray,
    bins_m: np.ndarray,
    min_diameter_m: float = 1.5,
) -> pd.DataFrame:
    """Rock density per km² in bins of relative elevation, by region.

    Dividing rock counts by the terrain area in each bin removes the
    shape of the terrain itself, so a flat profile means rocks ignore
    topography and a rising one means they collect on highs.
    """
    cell_km2 = maps.resolution_m**2 / 1e6
    rel = maps.relative_elevation
    out = []
    for code, region in ((1, "brain_coral"), (0, "outside")):
        terrain = rel[(region_grid == code)]
        terrain = terrain[np.isfinite(terrain)]
        sel = rocks[(rocks["region"] == region) & (rocks["diameter_m"] >= min_diameter_m)]
        r = sel["rel_elev_m"].to_numpy()
        r = r[np.isfinite(r)]
        n_t, _ = np.histogram(terrain, bins_m)
        n_r, _ = np.histogram(r, bins_m)
        area = n_t * cell_km2
        with np.errstate(divide="ignore", invalid="ignore"):
            dens = np.where(area > 0, n_r / area, np.nan)
            err = np.where(area > 0, np.sqrt(n_r) / area, np.nan)
        ks = stats.ks_2samp(r, terrain) if len(r) > 1 and len(terrain) > 1 else None
        for i in range(len(bins_m) - 1):
            out.append(
                {
                    "region": region,
                    "bin_lo_m": bins_m[i],
                    "bin_hi_m": bins_m[i + 1],
                    "terrain_km2": area[i],
                    "n_rocks": int(n_r[i]),
                    "density_per_km2": dens[i],
                    "density_err": err[i],
                    "rock_median_rel_m": float(np.median(r)) if len(r) else np.nan,
                    "terrain_median_rel_m": float(np.median(terrain)) if len(terrain) else np.nan,
                    "ks_stat": ks.statistic if ks else np.nan,
                    "ks_p": ks.pvalue if ks else np.nan,
                }
            )
    return pd.DataFrame(out)
