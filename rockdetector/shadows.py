"""Segment rock shadows and measure rock size from them."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from .gate import local_mean_std
from .labels import ImageGeometry

COLUMNS = [
    "row",
    "col",
    "area_px",
    "width_px",
    "length_px",
    "contrast",
    "prob",
    "diameter_m",
    "height_m",
    "area_m2",
]


@dataclass(frozen=True)
class ShadowParams:
    """Thresholds that turn a probability map into individual shadows."""

    prob_threshold: float = 0.5
    background_size: int = 15
    pixel_sigma: float = 1.0
    peak_sigma: float = 2.0
    min_area_px: int = 3
    max_area_px: int = 400
    max_elongation: float = 2.5
    grow_px: int = 2

    @property
    def halo(self) -> int:
        """Pixels of context a tile needs around its core."""
        return self.background_size // 2 + int(math.sqrt(self.max_area_px)) + self.grow_px


def shadow_zscore(image: np.ndarray, params: ShadowParams) -> np.ndarray:
    """Pixel brightness in standard deviations from the local mean."""
    img = np.asarray(image, dtype=np.float32)
    mean, std = local_mean_std(img, params.background_size)
    return (img - mean) / (std + 1e-3)


def classifier_support(
    z: np.ndarray, params: ShadowParams, nodata_mask: np.ndarray | None = None
) -> np.ndarray:
    """Pixels where the classifier's answer can change the result.

    A shadow pixel needs a detection within ``grow_px`` and must belong to
    a dark group whose darkest pixel passes ``peak_sigma``, so the
    classifier only has to run near such groups. Restricting it there
    gives the same shadows as running it everywhere.
    """
    dark = z < -params.pixel_sigma
    if nodata_mask is not None:
        dark &= ~nodata_mask
    labels, n = ndimage.label(dark, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros(z.shape, dtype=bool)
    ids = np.arange(1, n + 1)
    area = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    zmin = ndimage.minimum(z, labels, ids)
    ok = np.zeros(n + 1, dtype=bool)
    ok[1:] = (area >= params.min_area_px) & (zmin < -params.peak_sigma)
    support = ok[labels]
    if params.grow_px > 0:
        support = ndimage.binary_dilation(support, iterations=params.grow_px)
    return support


def segment_shadows(
    image: np.ndarray,
    prob: np.ndarray,
    params: ShadowParams,
    nodata: float | None = 0,
    z: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label shadows in one tile.

    A shadow is a connected group of pixels more than ``pixel_sigma``
    local standard deviations below the local mean, lying within
    ``grow_px`` of a classifier detection, whose darkest pixel is more
    than ``peak_sigma`` deviations below the mean.

    Returns the label image, the accepted label ids and the z-score image.
    """
    img = np.asarray(image, dtype=np.float32)
    if z is None:
        z = shadow_zscore(img, params)
    detect = np.asarray(prob) >= params.prob_threshold
    if params.grow_px > 0:
        detect = ndimage.binary_dilation(detect, iterations=params.grow_px)
    dark = (z < -params.pixel_sigma) & detect
    if nodata is not None:
        dark &= img != nodata
    labels, n = ndimage.label(dark, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return labels, np.zeros(0, dtype=int), z
    ids = np.arange(1, n + 1)
    area = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    zmin = ndimage.minimum(z, labels, ids)
    keep = (area >= params.min_area_px) & (area <= params.max_area_px) & (zmin < -params.peak_sigma)
    if params.max_elongation and keep.any():
        elong = elongation(labels, ids[keep])
        keep[np.nonzero(keep)[0][elong > params.max_elongation]] = False
    return labels, ids[keep], z


def elongation(labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Ratio of major to minor axis (from second moments) of each label.

    Rock shadows are compact; long thin dark streaks are usually terrain
    shading along troughs and are rejected by ``max_elongation``.
    """
    rr, cc = np.indices(labels.shape)
    w = np.ones(labels.shape)
    n = ndimage.sum(w, labels, ids)
    mr = ndimage.sum(rr, labels, ids) / n
    mc = ndimage.sum(cc, labels, ids) / n
    srr = ndimage.sum(rr * rr, labels, ids) / n - mr**2 + 1 / 12
    scc = ndimage.sum(cc * cc, labels, ids) / n - mc**2 + 1 / 12
    src = ndimage.sum(rr * cc, labels, ids) / n - mr * mc
    tr = srr + scc
    det = np.sqrt(np.maximum((srr - scc) ** 2 / 4 + src**2, 0))
    major = tr / 2 + det
    minor = np.maximum(tr / 2 - det, 1e-9)
    return np.sqrt(major / minor)


def measure_shadows(
    labels: np.ndarray,
    ids: np.ndarray,
    z: np.ndarray,
    prob: np.ndarray,
    geometry: ImageGeometry,
    offset: tuple[int, int] = (0, 0),
) -> pd.DataFrame:
    """Measure each labelled shadow and convert it to rock dimensions.

    Width is the extent across the shadow direction and is taken as the
    rock diameter; length is the extent along it, and height is
    length / tan(incidence) (Golombek et al. 2008). Without sun angles,
    the extent along columns and rows is used and height is NaN.
    """
    if len(ids) == 0:
        return pd.DataFrame(columns=COLUMNS)
    objects = ndimage.find_objects(labels)
    if geometry.has_sun:
        d_row, d_col = geometry.shadow_direction
    else:
        d_row, d_col = 0.0, 1.0
    rows: list[dict[str, float]] = []
    for i in ids:
        sl = objects[i - 1]
        if sl is None:
            continue
        rr, cc = np.nonzero(labels[sl] == i)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        along = rr * d_row + cc * d_col
        across = -rr * d_col + cc * d_row
        length = float(along.max() - along.min() + 1)
        width = float(across.max() - across.min() + 1)
        rows.append(
            {
                "row": float(rr.mean() + offset[0]),
                "col": float(cc.mean() + offset[1]),
                "area_px": float(len(rr)),
                "width_px": width,
                "length_px": length,
                "contrast": float(z[rr, cc].min()),
                "prob": float(np.max(prob[rr, cc])),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS[:7])
    s = geometry.scale_m
    df["diameter_m"] = df["width_px"] * s
    if geometry.has_sun and geometry.incidence_deg is not None:
        df["height_m"] = df["length_px"] * s / math.tan(math.radians(geometry.incidence_deg))
    else:
        df["height_m"] = np.nan
    df["area_m2"] = df["area_px"] * s * s
    return df
