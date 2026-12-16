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
