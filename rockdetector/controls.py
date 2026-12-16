"""Compare rock density between regions on matched terrain.

Brain coral and the ground around it sit on different slopes and relief, so
a raw density ratio mixes the effect of the terrain type with the effect of
the brain coral itself. Here the ground is binned by terrain (for example
100 m slope and local slope), each region's rocks and area are counted per
bin, and the outside density in each bin is applied to the inside area to
give the number of rocks brain coral would hold if it behaved like the
ground around it on the same terrain.
"""

from __future__ import annotations

import numpy as np


def matched_ratio(
    n_in: np.ndarray,
    area_in: np.ndarray,
    n_out: np.ndarray,
    area_out: np.ndarray,
    min_area: float = 0.0,
) -> dict[str, float]:
    """Observed ÷ expected inside rocks, with outside density applied bin by bin.

    Bins where the outside region has ``min_area`` or less of ground are
    left out of both sides; ``coverage`` is the share of the inside area kept.
    ``ratio_err`` is the Poisson error of the ratio from both counts.
    """
    n_in, area_in, n_out, area_out = (np.asarray(a, dtype=float) for a in (n_in, area_in, n_out, area_out))
    ok = area_out > min_area
    if not ok.any() or area_in.sum() <= 0:
        return {
            "ratio": float("nan"),
            "ratio_err": float("nan"),
            "coverage": 0.0,
            "observed": 0.0,
            "expected": 0.0,
        }
    dens_out = np.where(ok, n_out / np.where(ok, area_out, 1.0), 0.0)
    expected = float((dens_out * area_in)[ok].sum())
    observed = float(n_in[ok].sum())
    used_out = float(n_out[ok].sum())
    ratio = observed / expected if expected > 0 else float("nan")
    err = ratio * np.sqrt(1 / max(observed, 1) + 1 / max(used_out, 1))
    return {
        "ratio": ratio,
        "ratio_err": float(err),
        "coverage": float(area_in[ok].sum() / area_in.sum()),
        "observed": observed,
        "expected": expected,
    }


def scene_consistency(ratios: list[float] | np.ndarray) -> dict[str, float]:
    """Whether a density ratio is below 1 across scenes, treating each scene as one sample.

    Rocks within a scene are not independent (shared illumination, image
    quality and detector behaviour), so the test is across scenes: a
    two-sided sign test on how many ratios fall below 1, and a t-test on
    the log ratios with a 95% interval for their geometric mean.
    """
    from scipy import stats

    r = np.asarray(ratios, dtype=float)
    r = r[np.isfinite(r) & (r > 0)]
    n = int(r.size)
    below = int(np.sum(r < 1))
    logs = np.log(r)
    mean = float(logs.mean())
    sem = float(logs.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    t_crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    return {
        "n": n,
        "n_below_one": below,
        "sign_p": float(stats.binomtest(below, n, 0.5).pvalue) if n else float("nan"),
        "geo_mean": float(np.exp(mean)),
        "ci_low": float(np.exp(mean - t_crit * sem)),
        "ci_high": float(np.exp(mean + t_crit * sem)),
        "t_p": float(stats.ttest_1samp(logs, 0.0).pvalue) if n > 1 else float("nan"),
    }


def _ratio_from_sums(
    n_in: np.ndarray, a_in: np.ndarray, n_out: np.ndarray, a_out: np.ndarray, min_area: float
):
    """Matched ratio for stacks of bin totals (last axis = terrain bins)."""
    ok = a_out > min_area
    dens = np.where(ok, n_out / np.where(ok, a_out, 1.0), 0.0)
    expected = np.sum(np.where(ok, dens * a_in, 0.0), axis=-1)
    observed = np.sum(np.where(ok, n_in, 0.0), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(expected > 0, observed / expected, np.nan)


def bootstrap_matched_ratio(
    n_in: np.ndarray,
    a_in: np.ndarray,
    n_out: np.ndarray,
    a_out: np.ndarray,
    reps: int = 1000,
    seed: int = 0,
    min_area: float = 0.0,
) -> np.ndarray:
    """Bootstrap draws of :func:`matched_ratio`, resampling spatial tiles.

    Inputs are (tiles, terrain bins). Each draw resamples whole tiles with
    replacement, inside and outside parts together, so the spread includes
    the patchiness of rocks across a scene and not only counting noise.
    """
    n_in, a_in, n_out, a_out = (np.asarray(x, dtype=float) for x in (n_in, a_in, n_out, a_out))
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0, n_in.shape[0], n_in.shape[0])
        w = np.bincount(pick, minlength=n_in.shape[0]).astype(float)
        out[i] = _ratio_from_sums(w @ n_in, w @ a_in, w @ n_out, w @ a_out, min_area)
    return out


def random_patch_null(
    n: np.ndarray,
    area: np.ndarray,
    share: float = 0.3,
    reps: int = 1000,
    seed: int = 0,
    min_area: float = 0.0,
    ncols: int | None = None,
) -> np.ndarray:
    """Matched ratios for random sets of tiles playing the part of brain coral.

    On ground with no brain coral, a random ``share`` of the tiles is called
    "inside" and compared with the rest on matched terrain, as for a real
    mask. The spread of these ratios is what patchiness alone produces.

    With ``ncols`` (tiles stored row by row, ``ncols`` per row) the patch is
    instead a contiguous run of whole tile rows, an along-track strip, which
    like a real brain coral outcrop shares any large-scale trend in the scene.
    """
    n, area = np.asarray(n, dtype=float), np.asarray(area, dtype=float)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(share * n.shape[0])))
    n_tot, a_tot = n.sum(axis=0), area.sum(axis=0)
    out = np.empty(reps)
    if ncols:
        nrows = n.shape[0] // ncols
        krows = min(nrows - 1, max(1, int(round(share * nrows))))
    for i in range(reps):
        if ncols:
            start = rng.integers(0, nrows - krows + 1)
            pick = np.arange(start * ncols, (start + krows) * ncols)
        else:
            pick = rng.choice(n.shape[0], k, replace=False)
        ni, ai = n[pick].sum(axis=0), area[pick].sum(axis=0)
        out[i] = _ratio_from_sums(ni, ai, n_tot - ni, a_tot - ai, min_area)
    return out
