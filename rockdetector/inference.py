"""Whole-image rock detection with seam-free tiling."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import minimum_filter

from .classifier import RockClassifier


@dataclass(frozen=True)
class Tile:
    """A core region of the image and the padded region read around it."""

    row: int
    col: int
    height: int
    width: int
    pad_top: int
    pad_left: int
    pad_bottom: int
    pad_right: int

    @property
    def core(self) -> tuple[slice, slice]:
        return slice(self.row, self.row + self.height), slice(self.col, self.col + self.width)

    @property
    def padded(self) -> tuple[slice, slice]:
        return (
            slice(self.row - self.pad_top, self.row + self.height + self.pad_bottom),
            slice(self.col - self.pad_left, self.col + self.width + self.pad_right),
        )

    @property
    def inner(self) -> tuple[slice, slice]:
        """The core region in coordinates of the padded array."""
        return (
            slice(self.pad_top, self.pad_top + self.height),
            slice(self.pad_left, self.pad_left + self.width),
        )


def iter_tiles(shape: tuple[int, int], tile: int, halo: int) -> Iterator[Tile]:
    """Cover ``shape`` exactly once with cores of at most ``tile`` pixels.

    Each tile carries up to ``halo`` pixels of real neighbouring data on
    every side (less at the image border), so windows that straddle a
    core boundary see the same pixels as they would in the full image.
    """
    if tile <= 0 or halo < 0:
        raise ValueError("tile must be positive and halo non-negative")
    rows, cols = shape
    for r in range(0, rows, tile):
        for c in range(0, cols, tile):
            h = min(tile, rows - r)
            w = min(tile, cols - c)
            yield Tile(
                row=r,
                col=c,
                height=h,
                width=w,
                pad_top=min(halo, r),
                pad_left=min(halo, c),
                pad_bottom=min(halo, rows - r - h),
                pad_right=min(halo, cols - c - w),
            )


def probability_tile(
    padded: np.ndarray,
    model: RockClassifier,
    nodata: float | None = 0,
    batch: int = 200_000,
    where: np.ndarray | None = None,
) -> np.ndarray:
    """Rock probability for every pixel of a padded tile.

    The tile is reflect-padded by half a window so border pixels get a
    full window. Pixels whose window touches ``nodata`` get probability 0.
    """
    img = np.asarray(padded, dtype=np.float32)
    ws = model.window
    half = ws // 2
    prob = np.zeros(img.shape, dtype=np.float32)
    if img.size == 0:
        return prob
    big = np.pad(img, half, mode="reflect") if min(img.shape) > half else np.pad(img, half, mode="edge")
    windows = sliding_window_view(big, (ws, ws))
    if model.gate is not None:
        cand = model.gate.candidates(img)
    else:
        cand = np.ones(img.shape, dtype=bool)
    if where is not None:
        cand &= where
    if nodata is not None:
        cand &= minimum_filter(big, ws)[half : -half or None, half : -half or None] != nodata
        cand &= img != nodata
    rr, cc = np.nonzero(cand)
    for start in range(0, len(rr), batch):
        r = rr[start : start + batch]
        c = cc[start : start + batch]
        patches = windows[r, c].reshape(len(r), ws * ws)
        prob[r, c] = model.predict_proba(patches)
    return prob


def detect_image(
    image: np.ndarray,
    model: RockClassifier,
    tile: int = 1024,
    nodata: float | None = 0,
    progress: bool = False,
) -> np.ndarray:
    """Return a uint8 rock-probability map (0-255) for a whole image."""
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("image must be 2D")
    halo = model.window
    out = np.zeros(img.shape, dtype=np.uint8)
    tiles = list(iter_tiles(img.shape, tile, halo))
    iterator = tiles
    if progress:
        from tqdm import tqdm

        iterator = tqdm(tiles, desc="tiles")
    for t in iterator:
        padded = np.asarray(img[t.padded], dtype=np.float32)
        core = padded[t.inner]
        if nodata is not None and not np.any(core != nodata):
            continue
        prob = probability_tile(padded, model, nodata=nodata)
        out[t.core] = np.round(prob[t.inner] * 255).astype(np.uint8)
    return out
