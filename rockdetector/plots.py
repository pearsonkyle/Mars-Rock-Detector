"""Figures for the brain coral comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"brain_coral": "#c2410c", "outside": "#1d4ed8"}
NAMES = {"brain_coral": "Brain coral", "outside": "Outside"}


def plot_size_frequency(sfd: pd.DataFrame, path: str | Path) -> None:
    """Cumulative number of rocks per km² at least each diameter, log-log."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for region, grp in sfd.groupby("region"):
        ok = grp["cum_n_per_km2"] > 0
        ax.errorbar(
            grp["d_lo_m"][ok],
            grp["cum_n_per_km2"][ok],
            yerr=grp["cum_err"][ok],
            color=COLORS.get(region, "k"),
            marker="o",
            ms=3,
            lw=1.8,
            label=NAMES.get(region, region),
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rock diameter D (m)")
    ax.set_ylabel("Rocks per km², D or larger")
    ax.set_title("Cumulative size-frequency")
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
