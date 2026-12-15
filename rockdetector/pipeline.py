"""End-to-end rock finding over a whole image."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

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
    workers: int = 1,
) -> pd.DataFrame:
    """Detect, segment and measure every rock shadow in ``image``.

    Tiles overlap by a halo wide enough for the classifier window, the
    background statistics and the largest shadow, and a shadow is kept
    only by the tile whose core holds its centroid, so nothing is lost
    or double counted at tile seams. If ``shadow_mask`` (uint8, same
    shape as the image) is given, accepted shadow pixels are set to 255.
    With ``workers`` > 1 and a memory-mapped image, tiles run in parallel
    processes; results are identical to a single process.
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
    if workers > 1 and isinstance(img, np.memmap) and img.filename:
        jobs = [(t, nodata) for t in tiles]
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(img.filename), model, geometry, params),
        ) as pool:
            results = pool.map(_worker_tile, jobs, chunksize=1)
            if progress:
                from tqdm import tqdm

                results = tqdm(results, total=len(jobs), desc="tiles")
            for t, (df, sel) in zip(tiles, results):
                if df is None:
                    continue
                if shadow_mask is not None and sel is not None:
                    shadow_mask[t.core][sel] = 255
                frames.append(df)
    else:
        for t in iterator:
            df, sel = _process_tile(img, t, model, geometry, params, nodata, shadow_mask is not None)
            if df is None:
                continue
            if shadow_mask is not None and sel is not None:
                shadow_mask[t.core][sel] = 255
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _process_tile(img, t, model, geometry, params, nodata, want_mask):
    padded = np.asarray(img[t.padded], dtype=np.float32)
    if nodata is not None and not np.any(padded[t.inner] != nodata):
        return None, None
    z = shadow_zscore(padded, params)
    nodata_mask = padded == nodata if nodata is not None else None
    support = classifier_support(z, params, nodata_mask)
    prob = probability_tile(padded, model, nodata=nodata, where=support)
    labels, ids, z = segment_shadows(padded, prob, params, nodata=nodata, z=z)
    origin = (t.row - t.pad_top, t.col - t.pad_left)
    df = measure_shadows(labels, ids, z, prob, geometry, offset=origin)
    if df.empty:
        return None, None
    r_local = np.floor(df["row"].to_numpy()) - t.row
    c_local = np.floor(df["col"].to_numpy()) - t.col
    own = (r_local >= 0) & (r_local < t.height) & (c_local >= 0) & (c_local < t.width)
    df = df[own]
    sel = np.isin(labels[t.inner], ids[own]) if want_mask and len(df) else None
    return df, sel


_WORKER: dict = {}


def _init_worker(path, model, geometry, params) -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    _WORKER.update(img=np.load(path, mmap_mode="r"), model=model, geometry=geometry, params=params)


def _worker_tile(job):
    t, nodata = job
    w = _WORKER
    return _process_tile(w["img"], t, w["model"], w["geometry"], w["params"], nodata, True)
