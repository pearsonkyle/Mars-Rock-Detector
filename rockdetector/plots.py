"""Figures for the brain coral comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import cumulative_fractional_area, fit_golombek_k, golombek_cfa  # noqa: E402

COLORS = {"brain_coral": "#c2410c", "outside": "#1d4ed8"}
NAMES = {"brain_coral": "Brain coral", "outside": "Outside"}


def plot_size_frequency(
    rocks: pd.DataFrame, areas_km2: dict[str, float], path: str | Path, min_diameter_m: float = 1.5
) -> None:
    """Cumulative fractional area by diameter, with fitted Golombek curves."""
    grid = np.linspace(min_diameter_m, 6.0, 40)
    fit_grid = np.linspace(min_diameter_m, 4.0, 11)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for region, area in areas_km2.items():
        d = rocks.loc[rocks["region"] == region, "diameter_m"].to_numpy()
        if area <= 0 or len(d) == 0:
            continue
        cfa = cumulative_fractional_area(d, area * 1e6, grid)
        k = fit_golombek_k(fit_grid, cumulative_fractional_area(d, area * 1e6, fit_grid))
        ax.semilogy(grid, cfa, color=COLORS[region], lw=2, label=f"{NAMES[region]} (k = {k * 100:.1f}%)")
        ax.semilogy(grid, golombek_cfa(grid, k), color=COLORS[region], lw=1, ls="--")
    ax.set_xlabel("Rock diameter D (m)")
    ax.set_ylabel("Cumulative fractional area, D or larger")
    ax.set_title("Rock size-frequency; dashed = Golombek model")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_elevation_enrichment(enrich: pd.DataFrame, path: str | Path) -> None:
    """Rock density versus detrended elevation for each region."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for region, grp in enrich.groupby("region"):
        mid = 0.5 * (grp["bin_lo_m"] + grp["bin_hi_m"])
        ok = grp["terrain_km2"] > 0.01
        ax.errorbar(
            mid[ok],
            grp["density_per_km2"][ok],
            yerr=grp["density_err"][ok],
            color=COLORS.get(region, "k"),
            marker="o",
            ms=4,
            lw=1.5,
            capsize=2,
            label=NAMES.get(region, region),
        )
    ax.set_xlabel("Elevation relative to local 100 m plane (m)")
    ax.set_ylabel("Rocks per km² of terrain at that elevation")
    ax.set_title("Do rocks collect on highs or lows?")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
