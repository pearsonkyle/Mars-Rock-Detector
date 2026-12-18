"""End-to-end rock finding over a whole image."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .classifier import RockClassifier
from .confirm import ConfirmParams, apply_confirmation, confirm_scores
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
    prob_out: np.ndarray | None = None,
) -> pd.DataFrame:
    """Detect, segment and measure every rock shadow in ``image``.

    Tiles overlap by a halo wide enough for the classifier window, the
    background statistics and the largest shadow, and a shadow is kept
    only by the tile whose core holds its centroid, so nothing is lost
    or double counted at tile seams. If ``shadow_mask`` (uint8, same
    shape as the image) is given, accepted shadow pixels are set to 255.
    With ``workers`` > 1 and a memory-mapped image, tiles run in parallel
    processes; results are identical to a single process. If ``prob_out``
    (uint8, same shape) is given, it receives the classifier probability
    times 255 wherever the classifier ran, so later steps can reuse it.
    """
    params = params or ShadowParams()
    img = np.asarray(image) if not isinstance(image, np.memmap) else image
    if img.ndim != 2:
        raise ValueError("image must be 2D")
    if shadow_mask is not None and shadow_mask.shape != img.shape:
        raise ValueError("shadow_mask must match the image shape")
    if prob_out is not None and prob_out.shape != img.shape:
        raise ValueError("prob_out must match the image shape")
    want_prob = prob_out is not None
    halo = max(params.halo, model.window)
    tiles = list(iter_tiles(img.shape, tile, halo))
    iterator = tiles
    if progress:
        from tqdm import tqdm

        iterator = tqdm(tiles, desc="tiles")
    frames: list[pd.DataFrame] = []
    if workers > 1 and isinstance(img, np.memmap) and img.filename:
        jobs = [(t, nodata, want_prob) for t in tiles]
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(img.filename), model, geometry, params),
        ) as pool:
            results = pool.map(_worker_tile, jobs, chunksize=1)
            if progress:
                from tqdm import tqdm

                results = tqdm(results, total=len(jobs), desc="tiles")
            for t, (df, sel, pq) in zip(tiles, results):
                if pq is not None:
                    prob_out[t.core] = pq
                if df is None:
                    continue
                if shadow_mask is not None and sel is not None:
                    shadow_mask[t.core][sel] = 255
                frames.append(df)
    else:
        for t in iterator:
            df, sel, pq = _process_tile(
                img, t, model, geometry, params, nodata, shadow_mask is not None, want_prob
            )
            if pq is not None:
                prob_out[t.core] = pq
            if df is None:
                continue
            if shadow_mask is not None and sel is not None:
                shadow_mask[t.core][sel] = 255
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _process_tile(img, t, model, geometry, params, nodata, want_mask, want_prob=False):
    padded = np.asarray(img[t.padded], dtype=np.float32)
    if nodata is not None and not np.any(padded[t.inner] != nodata):
        return None, None, None
    z = shadow_zscore(padded, params)
    nodata_mask = padded == nodata if nodata is not None else None
    support = classifier_support(z, params, nodata_mask)
    prob = probability_tile(padded, model, nodata=nodata, where=support)
    pq = np.rint(prob[t.inner] * 255).astype(np.uint8) if want_prob else None
    labels, ids, z = segment_shadows(padded, prob, params, nodata=nodata, z=z)
    origin = (t.row - t.pad_top, t.col - t.pad_left)
    df = measure_shadows(labels, ids, z, prob, geometry, offset=origin)
    if df.empty:
        return None, None, pq
    r_local = np.floor(df["row"].to_numpy()) - t.row
    c_local = np.floor(df["col"].to_numpy()) - t.col
    own = (r_local >= 0) & (r_local < t.height) & (c_local >= 0) & (c_local < t.width)
    df = df[own]
    sel = np.isin(labels[t.inner], ids[own]) if want_mask and len(df) else None
    return df, sel, pq


_WORKER: dict = {}


def _init_worker(path, model, geometry, params) -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    _WORKER.update(img=np.load(path, mmap_mode="r"), model=model, geometry=geometry, params=params)


def _worker_tile(job):
    t, nodata, want_prob = job
    w = _WORKER
    return _process_tile(w["img"], t, w["model"], w["geometry"], w["params"], nodata, True, want_prob)


# Each level finds rocks whose shadows fit its classifier window: the 11 px window
# sees rocks up to about 7 px across at full resolution, up to 14 px at half.
PYRAMID_LEVELS = (1, 2, 4)
PYRAMID_EDGES_PX = (7.0, 14.0)


def downsample(image: np.ndarray, k: int, nodata: float | None = 0, chunk_rows: int = 4096) -> np.ndarray:
    """Block-mean ``k`` x ``k`` downsampling in row chunks; a block touching no-data is no-data."""
    img = image
    h, w = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    out = np.zeros((h // k, w // k), dtype=np.asarray(img[:1, :1]).dtype)
    step = max(k, (chunk_rows // k) * k)
    for r0 in range(0, h, step):
        block = np.asarray(img[r0 : min(r0 + step, h), :w], dtype=np.float32)
        b = block.reshape(block.shape[0] // k, k, w // k, k)
        mean = b.mean(axis=(1, 3))
        if nodata is not None:
            mean[(b == nodata).any(axis=(1, 3))] = nodata
        if np.issubdtype(out.dtype, np.integer):
            mean = np.rint(mean)
            if nodata is not None:
                # a valid block must not round onto the no-data value
                mean[(mean == nodata) & ~(b == nodata).any(axis=(1, 3))] = nodata + 1
        out[r0 // k : r0 // k + mean.shape[0]] = mean
    return out


def merge_levels(
    frames: dict[int, pd.DataFrame], scale_m: float, edges_px: tuple[float, ...] = PYRAMID_EDGES_PX
) -> pd.DataFrame:
    """One rock table from several resolutions.

    Level ``k`` keeps rocks whose measured diameter, in full-resolution
    pixels, falls in its band; then each kept rock removes the finer
    levels' detections inside its footprint, which are pieces of its
    shadow that the finer level saw on their own.
    """
    levels = sorted(frames)
    bounds = [0.0, *edges_px, np.inf]
    kept: dict[int, pd.DataFrame] = {}
    for i, k in enumerate(levels):
        df = frames[k]
        d_px = df["diameter_m"].to_numpy(float) / scale_m
        kept[k] = df[(d_px >= bounds[i]) & (d_px < bounds[i + 1])].assign(level=k)
    for i, k in enumerate(levels[1:], start=1):
        big = kept[k]
        if big.empty:
            continue
        centres = big[["row", "col"]].to_numpy(float)
        rad = big["diameter_m"].to_numpy(float) / scale_m / 2 + 2
        for fine in levels[:i]:
            f = kept[fine]
            if f.empty:
                continue
            tree = cKDTree(f[["row", "col"]].to_numpy(float))
            hit = np.zeros(len(f), dtype=bool)
            for idx in tree.query_ball_point(centres, rad):
                hit[idx] = True
            kept[fine] = f[~hit]
    frames_out = [kept[k] for k in levels if not kept[k].empty]
    if not frames_out:
        return pd.DataFrame(columns=[*COLUMNS, "level"])
    return pd.concat(frames_out, ignore_index=True)


def find_rocks_pyramid(
    image: np.ndarray,
    model: RockClassifier,
    geometry: ImageGeometry,
    params: ShadowParams | None = None,
    levels: tuple[int, ...] = PYRAMID_LEVELS,
    edges_px: tuple[float, ...] = PYRAMID_EDGES_PX,
    tile: int = 2048,
    nodata: float | None = 0,
    shadow_mask: np.ndarray | None = None,
    progress: bool = False,
    workers: int = 1,
    tmpdir: str | None = None,
) -> pd.DataFrame:
    """:func:`find_rocks` at full, half and quarter resolution, merged by size.

    The classifier window is 11 px, so at full resolution it sees only part
    of a shadow wider than about 7 px (1.75 m at 0.25 m/px) and those rocks
    are missed or measured small. Downsampled copies bring them back into
    the window. ``shadow_mask`` is filled from the full-resolution pass.

    Experimental: the classifier was trained on full-resolution windows
    only. On brain coral the coarse passes take the shading of troughs for
    boulders and, through the footprint rule, delete real small rocks under
    them, so this is not used for the survey until coarse-scale labels exist.
    """
    frames = _levels(
        image, model, geometry, params, levels, tile, nodata, shadow_mask, progress, workers, tmpdir
    )
    return merge_levels(frames, geometry.scale_m, edges_px)


def _levels(
    image,
    model,
    geometry,
    params,
    levels,
    tile,
    nodata,
    shadow_mask,
    progress,
    workers,
    tmpdir,
    prob_out=None,
):
    """:func:`find_rocks` at each pyramid level, in full-resolution coordinates."""
    import tempfile
    from dataclasses import replace

    frames: dict[int, pd.DataFrame] = {}
    for k in levels:
        if k == 1:
            frames[k] = find_rocks(
                image, model, geometry, params, tile, nodata, shadow_mask, progress, workers, prob_out
            )
            continue
        small = downsample(image, k, nodata)
        geo_k = replace(geometry, scale_m=geometry.scale_m * k)
        with tempfile.TemporaryDirectory(dir=tmpdir) as td:
            src: np.ndarray = small
            if workers > 1:
                path = f"{td}/level{k}.npy"
                np.save(path, small)
                del small
                src = np.load(path, mmap_mode="r")
            df = find_rocks(src, model, geo_k, params, tile, nodata, None, progress, workers)
            del src
        df = df.copy()
        df["row"] = df["row"] * k + (k - 1) / 2
        df["col"] = df["col"] * k + (k - 1) / 2
        for col, p in (("area_px", 2), ("width_px", 1), ("length_px", 1)):
            if col in df:
                df[col] = df[col] * k**p
        frames[k] = df
    return frames


MULTISCALE_LEVELS = (1, 2)
MULTISCALE_EDGES_PX = (7.0,)


def find_rocks_multiscale(
    image: np.ndarray,
    model: RockClassifier,
    geometry: ImageGeometry,
    params: ShadowParams | None = None,
    confirm: ConfirmParams | None = None,
    tile: int = 2048,
    nodata: float | None = 0,
    shadow_mask: np.ndarray | None = None,
    progress: bool = False,
    workers: int = 1,
    tmpdir: str | None = None,
) -> pd.DataFrame:
    """Rocks of every size up to ``confirm.max_diameter_m`` with one classifier.

    Full- and half-resolution passes propose rocks; each proposal of
    ``confirm.min_diameter_m`` or more must pass the full-resolution check
    in :mod:`rockdetector.confirm` before it counts, or before it can
    replace the full-resolution fragments of its shadow. Smaller rocks are
    exactly those of :func:`find_rocks`, less any that lie inside a
    confirmed big rock's shadow.
    """
    import tempfile

    confirm = confirm or ConfirmParams()
    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        # the full-resolution pass keeps its probabilities so the check need not recompute them
        prob = np.lib.format.open_memmap(f"{td}/prob.npy", mode="w+", dtype=np.uint8, shape=image.shape)
        frames = _levels(
            image,
            model,
            geometry,
            params,
            MULTISCALE_LEVELS,
            tile,
            nodata,
            shadow_mask,
            progress,
            workers,
            tmpdir,
            prob,
        )
        prob.flush()
        for k, df in frames.items():
            big = df["diameter_m"].to_numpy(float) >= confirm.min_diameter_m
            scores = pd.DataFrame(
                {"pmax": np.ones(len(df)), "fdet": np.ones(len(df)), "edge_w": np.zeros(len(df))},
                index=df.index,
            )
            if big.any():
                got = confirm_scores(
                    image, df[big], model, geometry.scale_m, params, nodata, prob_map=prob, workers=workers
                )
                scores.loc[big] = got[scores.columns].to_numpy()
            scored = df.assign(pmax=scores["pmax"], fdet=scores["fdet"], edge_w=scores["edge_w"])
            frames[k] = apply_confirmation(scored, scores, confirm)
        del prob
    return merge_levels(frames, geometry.scale_m, MULTISCALE_EDGES_PX)
