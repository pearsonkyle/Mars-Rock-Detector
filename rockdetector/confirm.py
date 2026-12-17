"""Confirm big-rock detections with the full-resolution classifier.

One classifier serves every size. Its 11 px window sees all of a small
rock's shadow, so it finds small rocks directly. A shadow wider than about
7 px (1.75 m at 0.25 m/px) only fits the window in a half-resolution copy of
the image, where it looks like a small rock does at full resolution; that
pass proposes big rocks. Brain coral trough shading also looks like a shadow
at half resolution, though, so each proposal of ``min_diameter_m`` or more
is checked back at full resolution: a real shadow has a crisp edge that the
classifier fires on strongly (``pmax``), and most of its dark pixels lie next
to such detections (``fdet``). Soft shading has neither. A shadow too wide
for the window can still be confirmed by a sharp edge: its darkening happens
within ``max_edge_width_px`` pixels (``edge_w``, contrast divided by the
steepest brightness gradient), where shading fades over several.

Thresholds come from 184 hand labels of big-rock candidates across 13 brain
coral scenes (benchmarks/big_rock_labels.py); the rates there are in-sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from .classifier import RockClassifier
from .inference import probability_tile
from .shadows import ShadowParams, classifier_support, shadow_zscore


@dataclass(frozen=True)
class ConfirmParams:
    """When a detection counts as a confirmed big rock."""

    min_diameter_m: float = 1.5
    max_diameter_m: float = 3.0
    min_prob: float = 0.99
    min_detected_fraction: float = 0.85
    max_edge_width_px: float = 2.6


def confirm_scores(
    image: np.ndarray,
    rocks: pd.DataFrame,
    model: RockClassifier,
    scale_m: float,
    params: ShadowParams | None = None,
    nodata: float | None = 0,
    tile: int = 1024,
    prob_map: np.ndarray | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """Full-resolution evidence for each rock in ``rocks`` (row, col, diameter_m).

    Within a disc of the rock's diameter around its centre: ``pmax`` is the
    highest classifier probability, and ``fdet`` the fraction of dark pixels
    (more than ``pixel_sigma`` below the local mean) within ``grow_px`` of a
    pixel the classifier calls rock. ``edge_w`` is the shadow's contrast
    against the ground around it divided by the steepest brightness gradient
    at its edge, in pixels. Rows line up with ``rocks``.

    Rocks are scored a tile at a time; each tile reads enough context that
    every rock sees the same pixels as it would in the whole image.
    ``prob_map`` (uint8, probability times 255, as written by
    :func:`rockdetector.pipeline.find_rocks`) saves running the classifier again.
    With ``workers`` > 1 and memory-mapped arrays, tiles run in parallel processes.
    """
    params = params or ShadowParams()
    out = np.zeros((len(rocks), 3), dtype=np.float32)
    out[:, 2] = np.inf
    if len(rocks) == 0:
        return pd.DataFrame(out, columns=["pmax", "fdet", "edge_w"], index=rocks.index)
    rows = rocks["row"].to_numpy(float)
    cols = rocks["col"].to_numpy(float)
    rad = np.maximum(2.0, rocks["diameter_m"].to_numpy(float) / scale_m / 2)
    reach = int(math.ceil(rad.max())) + RING_OUTER_PX + 1
    halo = reach + model.window // 2 + params.background_size // 2 + 2
    h, w = image.shape
    tr = np.clip(np.floor(rows).astype(np.int64) // tile, 0, (h - 1) // tile)
    tc = np.clip(np.floor(cols).astype(np.int64) // tile, 0, (w - 1) // tile)
    order = np.lexsort((tc, tr))
    keys = tr[order] * (w // tile + 1) + tc[order]
    splits = np.flatnonzero(np.diff(keys)) + 1
    jobs = []
    for group in np.split(order, splits):
        r0 = max(int(tr[group[0]]) * tile - halo, 0)
        c0 = max(int(tc[group[0]]) * tile - halo, 0)
        r1 = min((int(tr[group[0]]) + 1) * tile + halo, h)
        c1 = min((int(tc[group[0]]) + 1) * tile + halo, w)
        jobs.append((group, (r0, r1, c0, c1), rows[group] - r0, cols[group] - c0, rad[group]))
    shared = _memmap_paths(image, prob_map)
    if workers > 1 and shared is not None:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(*shared, model, params, nodata)
        ) as pool:
            for job, res in zip(jobs, pool.map(_worker_job, [j[1:] for j in jobs], chunksize=4)):
                out[job[0]] = res
    else:
        for group, box, r, c, rr in jobs:
            out[group] = _score_box(image, prob_map, box, r, c, rr, model, params, nodata)
    return pd.DataFrame(out, columns=["pmax", "fdet", "edge_w"], index=rocks.index)


def _memmap_paths(image, prob_map) -> tuple[str, str | None] | None:
    img_path = getattr(image, "filename", None)
    if not isinstance(image, np.memmap) or not img_path:
        return None
    if prob_map is None:
        return str(img_path), None
    prob_path = getattr(prob_map, "filename", None)
    if not isinstance(prob_map, np.memmap) or not prob_path:
        return None
    return str(img_path), str(prob_path)


def _score_box(image, prob_map, box, rows, cols, rad, model, params, nodata) -> np.ndarray:
    r0, r1, c0, c1 = box
    region = np.asarray(image[r0:r1, c0:c1], dtype=np.float32)
    known = None if prob_map is None else np.asarray(prob_map[r0:r1, c0:c1], dtype=np.float32) / 255
    return _score_region(region, rows, cols, rad, model, params, nodata, known)


_WORKER: dict = {}


def _init_worker(img_path, prob_path, model, params, nodata) -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    _WORKER.update(
        img=np.load(img_path, mmap_mode="r"),
        prob=None if prob_path is None else np.load(prob_path, mmap_mode="r"),
        model=model,
        params=params,
        nodata=nodata,
    )


def _worker_job(job) -> np.ndarray:
    box, rows, cols, rad = job
    w = _WORKER
    return _score_box(w["img"], w["prob"], box, rows, cols, rad, w["model"], w["params"], w["nodata"])


RING_OUTER_PX = 12


def _score_region(region, rows, cols, rad, model, params, nodata, known=None) -> np.ndarray:
    """Score rocks whose centres lie in ``region`` (local coordinates)."""
    near = np.zeros(region.shape, dtype=bool)
    ri = np.clip(np.round(rows).astype(int), 0, region.shape[0] - 1)
    ci = np.clip(np.round(cols).astype(int), 0, region.shape[1] - 1)
    near[ri, ci] = True
    grow = int(math.ceil(rad.max())) + params.grow_px + 1
    near = ndimage.binary_dilation(near, structure=_disc(grow))
    valid = region != nodata if nodata is not None else np.ones(region.shape, dtype=bool)
    z = shadow_zscore(region, params)
    if known is not None:
        prob = known
    else:
        # as in find_rocks, the classifier runs only where it can change a shadow
        near &= classifier_support(z, params, ~valid)
        prob = probability_tile(region, model, nodata=nodata, where=near)
    det = ndimage.binary_dilation(prob >= params.prob_threshold, iterations=params.grow_px)
    dark = (z < -params.pixel_sigma) & valid
    g = ndimage.gaussian_filter(region, 0.7)
    grad = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)) / 8
    out = np.zeros((len(rows), 3), dtype=np.float32)
    out[:, 2] = np.inf
    for j, (r, c, rr) in enumerate(zip(rows, cols, rad)):
        half = int(math.ceil(rr)) + RING_OUTER_PX + 1
        a0, b0 = max(int(round(r)) - half, 0), max(int(round(c)) - half, 0)
        a1, b1 = (
            min(int(round(r)) + half + 1, region.shape[0]),
            min(int(round(c)) + half + 1, region.shape[1]),
        )
        sl = (slice(a0, a1), slice(b0, b1))
        yy, xx = np.ogrid[a0:a1, b0:b1]
        dist = np.hypot(yy - r, xx - c)
        foot = dist <= rr
        if foot.any():
            out[j, 0] = prob[sl][foot].max()
        d = dark[sl] & foot
        if d.any():
            out[j, 1] = det[sl][d].mean()
        out[j, 2] = _edge_width(region[sl], g[sl], grad[sl], valid[sl], dist, rr)
    return out


def _disc(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return np.hypot(yy, xx) <= radius


def _edge_width(region, g, grad, valid, dist, rad) -> float:
    foot = (dist <= rad) & valid
    ring = (dist > rad + 4) & (dist <= rad + RING_OUTER_PX) & valid
    edge = (dist <= rad + 3) & valid
    if not foot.any() or not ring.any():
        return float("inf")
    contrast = float(np.median(region[ring]) - np.percentile(g[foot], 5))
    steepest = float(grad[edge].max())
    if contrast <= 0 or steepest <= 0:
        return float("inf")
    return contrast / steepest


def edge_width(region: np.ndarray, dist: np.ndarray, rad: float, nodata: float | None = 0) -> float:
    """Pixels over which a shadow darkens: contrast / steepest gradient near its edge.

    ``dist`` is each pixel's distance from the shadow centre. Contrast is the
    median of a ring of ground 4 to 12 px outside the disc of radius ``rad``
    minus the darkest 5 % of the disc, after light smoothing.
    """
    region = np.asarray(region, dtype=np.float32)
    valid = region != nodata if nodata is not None else np.ones(region.shape, dtype=bool)
    g = ndimage.gaussian_filter(region, 0.7)
    grad = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)) / 8
    return _edge_width(region, g, grad, valid, dist, rad)


def confirmed(scores: pd.DataFrame, params: ConfirmParams) -> np.ndarray:
    """True where the full-resolution evidence passes: strong and covering, or sharp-edged."""
    strong = (scores["pmax"].to_numpy() >= params.min_prob) & (
        scores["fdet"].to_numpy() >= params.min_detected_fraction
    )
    return strong | (scores["edge_w"].to_numpy() <= params.max_edge_width_px)


def apply_confirmation(rocks: pd.DataFrame, scores: pd.DataFrame, params: ConfirmParams) -> pd.DataFrame:
    """Keep rocks under ``min_diameter_m``, and bigger ones up to the cap only if confirmed."""
    if len(rocks) != len(scores):
        raise ValueError("rocks and scores differ in length")
    d = rocks["diameter_m"].to_numpy(float)
    ok = confirmed(scores, params)
    keep = (d < params.min_diameter_m) | (ok & (d <= params.max_diameter_m))
    return rocks[keep]
