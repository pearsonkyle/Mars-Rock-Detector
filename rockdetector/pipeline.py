"""End-to-end rock finding over a whole image."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .classifier import RockClassifier
from .inference import iter_tiles, probability_tile
from .labels import ImageGeometry
from .shadows import (
    COLUMNS,
    ShadowParams,
    classifier_support,
    measure_shadows,
    segment_shadows,
    shadow_zscore,
)


def find_rocks(
    image: np.ndarray,
    model: RockClassifier,
    geometry: ImageGeometry,
    params: ShadowParams | None = None,
    tile: int = 2048,
    nodata: float | None = 0,
    shadow_mask: np.ndarray | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Detect, segment and measure every rock shadow in ``image``.

    Tiles overlap by a halo wide enough for the classifier window, the
    background statistics and the largest shadow, and a shadow is kept
    only by the tile whose core holds its centroid, so nothing is lost
    or double counted at tile seams. If ``shadow_mask`` (uint8, same
    shape as the image) is given, accepted shadow pixels are set to 255.
    """
    params = params or ShadowParams()
    img = np.asarray(image) if not isinstance(image, np.memmap) else image
    if img.ndim != 2:
        raise ValueError("image must be 2D")
    if shadow_mask is not None and shadow_mask.shape != img.shape:
        raise ValueError("shadow_mask must match the image shape")
    halo = max(params.halo, model.window)
    tiles = list(iter_tiles(img.shape, tile, halo))
    iterator = tiles
    if progress:
        from tqdm import tqdm

        iterator = tqdm(tiles, desc="tiles")
    frames: list[pd.DataFrame] = []
    for t in iterator:
        padded = np.asarray(img[t.padded], dtype=np.float32)
        if nodata is not None and not np.any(padded[t.inner] != nodata):
            continue
        z = shadow_zscore(padded, params)
        nodata_mask = padded == nodata if nodata is not None else None
        support = classifier_support(z, params, nodata_mask)
        prob = probability_tile(padded, model, nodata=nodata, where=support)
        labels, ids, z = segment_shadows(padded, prob, params, nodata=nodata, z=z)
        origin = (t.row - t.pad_top, t.col - t.pad_left)
        df = measure_shadows(labels, ids, z, prob, geometry, offset=origin)
        if df.empty:
            continue
        r_local = np.floor(df["row"].to_numpy()) - t.row
        c_local = np.floor(df["col"].to_numpy()) - t.col
        own = (r_local >= 0) & (r_local < t.height) & (c_local >= 0) & (c_local < t.width)
        df = df[own]
        if shadow_mask is not None and len(df):
            kept = ids[own]
            sel = np.isin(labels[t.inner], kept)
            shadow_mask[t.core][sel] = 255
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)
