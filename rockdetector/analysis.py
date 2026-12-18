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
    local_slope_deg: np.ndarray | None = None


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
    z = np.array(dem, dtype=np.float64)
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
    return TerrainMaps(rel, slope, transform, res, local_slope_deg=local_slope(z, res))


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


def local_slope(z: np.ndarray, res: float, smooth_px: int = 3) -> np.ndarray:
    """Slope in degrees at the DEM's own posting, lightly smoothed.

    Unlike the plane-fit slope, which describes the ~100 m surface, this
    resolves the flanks of individual brain coral ridges and troughs.
    """
    valid = np.isfinite(z)
    # float32 throughout: a full HiRISE DTM has ~10^8 cells
    zf = np.where(valid, z, 0.0).astype(np.float32)
    n = ndimage.uniform_filter(valid.astype(np.float32), smooth_px, mode="nearest")
    zs = ndimage.uniform_filter(zf, smooth_px, mode="nearest")
    del zf
    zs /= np.maximum(n, 1e-6)
    gy, gx = np.gradient(zs, res)
    del zs
    out = np.hypot(gx, gy)
    del gx, gy
    np.arctan(out, out=out)
    np.degrees(out, out=out)
    out[(n < 0.99) | ~valid] = np.nan
    return out


def local_relief(z: np.ndarray, res: float, window_m: float) -> np.ndarray:
    """Highest minus lowest elevation in a square window around each DEM cell.

    With the window about one brain coral wavelength across, this is the
    base-to-crest height of the ridges. Cells whose window touches a gap
    are NaN.
    """
    size = max(3, int(round(window_m / res)) | 1)
    z = np.asarray(z, dtype=np.float32)
    valid = np.isfinite(z)
    hi = ndimage.maximum_filter(np.where(valid, z, -np.inf), size, mode="nearest")
    lo = ndimage.minimum_filter(np.where(valid, z, np.inf), size, mode="nearest")
    out = (hi - lo).astype(np.float32)
    out[~ndimage.minimum_filter(valid, size, mode="nearest")] = np.nan
    return out


def share_at_most(values: np.ndarray, region_grid: np.ndarray, code: int, limit: float) -> float:
    """Fraction of a region's valid cells whose value is at most ``limit``."""
    v = np.asarray(values)[(region_grid == code)]
    v = v[np.isfinite(v)]
    return float((v <= limit).mean()) if len(v) else float("nan")


def sample_grid(
    grid: np.ndarray, grid_transform: Affine, image_transform: Affine, rows: np.ndarray, cols: np.ndarray
) -> np.ndarray:
    """Values of a georeferenced grid at image pixel positions; NaN off the grid."""
    xs, ys = image_transform @ (np.asarray(cols) + 0.5, np.asarray(rows) + 0.5)
    dc, dr = ~grid_transform @ (xs, ys)
    dr = np.floor(dr).astype(np.int64)
    dc = np.floor(dc).astype(np.int64)
    h, w = grid.shape
    ok = (dr >= 0) & (dr < h) & (dc >= 0) & (dc < w)
    out = np.full(len(dr), np.nan, dtype=np.float32)
    out[ok] = grid[dr[ok], dc[ok]]
    return out


def sample_terrain(
    maps: TerrainMaps, image_transform: Affine, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Relative elevation and plane slope at image pixel positions (georeferenced)."""
    return (
        sample_grid(maps.relative_elevation, maps.transform, image_transform, rows, cols),
        sample_grid(maps.slope_deg, maps.transform, image_transform, rows, cols),
    )


def terrain_region_grid(
    maps: TerrainMaps,
    image_transform: Affine,
    image_shape: tuple[int, int],
    brain_mask: np.ndarray,
    image_valid: np.ndarray | None = None,
    chunk: int = 1024,
) -> np.ndarray:
    """Region code for every DEM cell: 1 brain coral, 0 outside, -1 not imaged.

    Worked in blocks of ``chunk`` rows so the pixel coordinates of a 10^8-cell
    DTM never sit in memory all at once.
    """
    h, w = maps.relative_elevation.shape
    code = np.full((h, w), -1, dtype=np.int8)
    cc = np.arange(w) + 0.5
    for r0 in range(0, h, chunk):
        rows = np.arange(r0, min(r0 + chunk, h)) + 0.5
        c2, r2 = np.meshgrid(cc, rows)
        xs, ys = maps.transform @ (c2, r2)
        ic, ir = ~image_transform @ (xs, ys)
        del c2, r2, xs, ys
        inside = (ir >= 0) & (ir < image_shape[0]) & (ic >= 0) & (ic < image_shape[1])
        ir, ic = ir[inside], ic[inside]
        block = np.full(inside.shape, -1, dtype=np.int8)
        sub = (mask_at(brain_mask, image_shape, ir, ic) > 0).astype(np.int8)
        if image_valid is not None:
            sub[mask_at(image_valid, image_shape, ir, ic) == 0] = -1
        block[inside] = sub
        code[r0 : r0 + block.shape[0]] = block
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


def terrain_enrichment(
    rocks: pd.DataFrame,
    terrain_values: np.ndarray,
    rock_column: str,
    region_grid: np.ndarray,
    bins: np.ndarray,
    cell_km2: float,
    min_diameter_m: float = 1.5,
) -> pd.DataFrame:
    """Rock density per km² of terrain in bins of a terrain property, by region.

    Dividing rock counts by the terrain area in each bin removes how common
    each value is, so a flat profile means rocks ignore that property.
    """
    out = []
    for code, region in ((1, "brain_coral"), (0, "outside")):
        terrain = terrain_values[(region_grid == code)]
        terrain = terrain[np.isfinite(terrain)]
        sel = rocks[(rocks["region"] == region) & (rocks["diameter_m"] >= min_diameter_m)]
        r = sel[rock_column].to_numpy(dtype=float)
        r = r[np.isfinite(r)]
        n_t, _ = np.histogram(terrain, bins)
        n_r, _ = np.histogram(r, bins)
        area = n_t * cell_km2
        with np.errstate(divide="ignore", invalid="ignore"):
            dens = np.where(area > 0, n_r / area, np.nan)
            err = np.where(area > 0, np.sqrt(n_r) / area, np.nan)
        ks = stats.ks_2samp(r, terrain) if len(r) > 1 and len(terrain) > 1 else None
        for i in range(len(bins) - 1):
            out.append(
                {
                    "region": region,
                    "bin_lo": bins[i],
                    "bin_hi": bins[i + 1],
                    "terrain_km2": area[i],
                    "n_rocks": int(n_r[i]),
                    "density_per_km2": dens[i],
                    "density_err": err[i],
                    "rock_median": float(np.median(r)) if len(r) else np.nan,
                    "terrain_median": float(np.median(terrain)) if len(terrain) else np.nan,
                    "ks_stat": ks.statistic if ks else np.nan,
                    "ks_p": ks.pvalue if ks else np.nan,
                }
            )
    return pd.DataFrame(out)


def elevation_enrichment(
    rocks: pd.DataFrame,
    maps: TerrainMaps,
    region_grid: np.ndarray,
    bins_m: np.ndarray,
    min_diameter_m: float = 1.5,
) -> pd.DataFrame:
    """Rock density per km² in bins of relative elevation, by region."""
    out = terrain_enrichment(
        rocks,
        maps.relative_elevation,
        "rel_elev_m",
        region_grid,
        bins_m,
        maps.resolution_m**2 / 1e6,
        min_diameter_m,
    )
    return out.rename(
        columns={
            "bin_lo": "bin_lo_m",
            "bin_hi": "bin_hi_m",
            "rock_median": "rock_median_rel_m",
            "terrain_median": "terrain_median_rel_m",
        }
    )


def slope_enrichment(
    rocks: pd.DataFrame,
    maps: TerrainMaps,
    region_grid: np.ndarray,
    bins_deg: np.ndarray,
    min_diameter_m: float = 1.5,
    local: bool = False,
) -> pd.DataFrame:
    """Rock density per km² in bins of slope, by region.

    ``local=True`` uses the slope at the DEM's own posting (ridge flanks);
    otherwise the slope of the plane fitted in the analysis box.
    """
    if local and maps.local_slope_deg is None:
        raise ValueError("these terrain maps have no local slope")
    values, column = (maps.local_slope_deg, "local_slope_deg") if local else (maps.slope_deg, "slope_deg")
    out = terrain_enrichment(
        rocks, values, column, region_grid, bins_deg, maps.resolution_m**2 / 1e6, min_diameter_m
    )
    return out.rename(
        columns={
            "bin_lo": "bin_lo_deg",
            "bin_hi": "bin_hi_deg",
            "rock_median": "rock_median_slope_deg",
            "terrain_median": "terrain_median_slope_deg",
        }
    )
