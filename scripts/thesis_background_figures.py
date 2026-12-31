# Copyright (C) 2026 Francesco Borra
#

# ruff: noqa: T201
r"""PDF figures of the background fits for the thesis, from the saved fits.

No refit. For every group it writes to ``--outdir`` (default ``plots/ch4``)::

    bkgfit-<group>.pdf   fig:bdm-bkgfit
    ppc-<group>.pdf      fig:bdm-gof, left panel
    loo-pit-<group>.pdf  fig:bdm-gof, right panel
    corner-<group>.pdf   appendix: joint posterior, with the priors

The style is the one of ``notebooks/ch4_plots.ipynb``. The figures carry no
title: the caption gives the group, and the goodness-of-fit figures have it in
the upper right corner.

Example, from the repository root on NERSC::

    PYTHONPATH=src pixi run python3 scripts/thesis_background_figures.py \
        --config configs/nersc.yaml
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from scipy.stats import lognorm, norm

from bosonic_dm.config import AnalysisConfig, load_analysis_config
from bosonic_dm.fitting.background_fit import (
    BACKGROUND_PARAMETERS,
    BackgroundFitSummary,
    LooPitCheck,
    PredictiveCheck,
    load_background_fit,
    load_stan_data,
)
from bosonic_dm.pipeline.background import (
    background_fit_dir,
    group_slug,
    load_background_groups,
    open_background_posterior,
    resolve_background_groups,
)
from bosonic_dm.plotting.background_fit import (
    _excluded_windows,
    _quantile_band,
    _replicated_counts,
    _smooth_curve,
    background_loo_pit,
    background_predictive_checks,
    excluded_window_excess,
    normalized_residuals,
    posterior_draws,
)

# Same palette (Paul Tol "vibrant") and rcParams as notebooks/ch4_plots.ipynb.
BLUE, ORANGE, RED, GREY = "#0077BB", "#EE7733", "#CC3311", "#BBBBBB"
INK = "#3d3d3d"
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 16,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 1.1,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": False,
    "legend.fontsize": 15,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
}
COMPONENTS = {
    "expected_2nu": (BLUE, r"$2\nu\beta\beta$"),
    "expected_ar39": (ORANGE, r"$^{39}$Ar"),
}
#: Stan name -> thesis symbol (Eq. bdm-ar39) and unit of the axis.
PARAMETERS = {
    "N_2nu": (r"$N_{2\nu}$ ($10^4$)", 1e4),
    "N_ar39": (r"$N_{\mathrm{Ar}}$ ($10^5$)", 1e5),
    "mu": ("$p$", 1.0),
    "sigma": ("$q$", 1.0),
    "tau": (r"$\tau$", 1.0),
    "base_alpha": (r"$\alpha$", 1.0),
    "base_beta": (r"$\beta$", 1.0),
}
PREDICTIVE_PROB = 0.95
#: Size of the goodness-of-fit figures, printed side by side in the thesis.
CHECK_SIZE = (5.2, 3.3)
#: Names of the groups in the thesis, where they differ from the config.
GROUP_LABELS = {"ICPC_group1": "ICPC 1", "ICPC_group2": "ICPC 2", "COAX": "Coax"}
RESIDUAL_LIMIT = 5.0
#: Smallest distance [keV] between the significance labels of two windows.
LABEL_GAP_KEV = 26.0


def _shade_windows(ax: Axes, edges: np.ndarray, used: np.ndarray) -> None:
    for idx in _excluded_windows(used):
        ax.axvspan(edges[idx[0]], edges[idx[-1] + 1], color=GREY, alpha=0.45, lw=0)


def _label_positions(centres: Sequence[float]) -> np.ndarray:
    """Centres moved apart, in pairs, where the labels would overlap."""
    x = np.asarray(centres, dtype=float).copy()
    for i in range(1, x.size):
        shift = 0.5 * max(0.0, LABEL_GAP_KEV - (x[i] - x[i - 1]))
        x[i - 1] -= shift
        x[i] += shift
    return x


def plot_fit(summary: BackgroundFitSummary, posterior: Any) -> Figure:
    """Data, fitted components and normalised residuals of one group."""
    edges, used, counts = summary.bin_edges, summary.used_in_fit, summary.counts
    centres = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[1] - edges[0])
    fig = plt.figure(figsize=(10, 7.5))
    grid = fig.add_gridspec(
        2, 2, height_ratios=[3, 1.2], width_ratios=[7, 1], hspace=0.07, wspace=0.04
    )
    ax = fig.add_subplot(grid[0, 0])
    ax_res = fig.add_subplot(grid[1, 0], sharex=ax)
    ax_hist = fig.add_subplot(grid[1, 1], sharey=ax_res)

    top = float(counts.max())
    replicas = _replicated_counts(posterior)
    if replicas is not None:
        lo, hi = _quantile_band(replicas, PREDICTIVE_PROB)
        ax.fill_between(
            edges,
            np.append(lo, lo[-1]),
            np.append(hi, hi[-1]),
            step="post",
            color=GREY,
            alpha=0.6,
            lw=0,
            label=f"{100 * PREDICTIVE_PROB:.0f}% predictive",
        )
        top = max(top, float(hi.max()))
    ax.plot(centres, counts, ".", ms=3, color=INK, label="Data")
    for name, (color, label) in COMPONENTS.items():
        curve = _smooth_curve(edges, summary.component_medians[name])
        ax.plot(*curve, color=color, lw=2, label=label)
    ax.plot(
        *_smooth_curve(edges, summary.b_hat), color=RED, lw=2, label=r"Total, $\hat{B}$"
    )
    for axis in (ax, ax_res):
        _shade_windows(axis, edges, used)
    if not used.all():
        windows = excluded_window_excess(summary, counts)
        for x, sigma in zip(
            _label_positions(windows["centre_keV"].to_list()),
            windows["significance"],
            strict=True,
        ):
            ax.text(
                x,
                0.98,
                rf"${round(sigma, 1) + 0.0:+.1f}\sigma$",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                ha="center",
                va="top",
                fontsize=13,
            )
    unit = "keV" if width == 1 else f"({width:g} keV)"
    # Start at one count; the headroom holds the legend and the labels.
    ax.set(ylabel=f"Counts / {unit}", yscale="log", ylim=(1, 12 * top))
    ax.tick_params(labelbottom=False)
    # Between the labels of the 352 and 911 keV windows.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.54, 1.0),
        ncols=2,
        fontsize=14,
        handlelength=1.4,
        columnspacing=1.2,
    )

    pulls = normalized_residuals(summary, counts)[used]
    shown = np.clip(pulls, -0.95 * RESIDUAL_LIMIT, 0.95 * RESIDUAL_LIMIT)
    beyond = np.abs(pulls) > RESIDUAL_LIMIT
    ax_res.plot(centres[used][~beyond], shown[~beyond], ".", ms=3, color=INK)
    for sign, marker in ((1, "^"), (-1, "v")):
        out = beyond & (sign * pulls > 0)
        ax_res.plot(centres[used][out], shown[out], marker, ms=6, color=RED)
    for level in (-2, 0, 2):
        for axis in (ax_res, ax_hist):
            axis.axhline(level, color=INK, lw=0.8, ls="-" if level == 0 else "--")
    ax_res.set(
        xlabel="Energy (keV)",
        ylabel="Residuals",
        xlim=(edges[0], edges[-1]),
        ylim=(-RESIDUAL_LIMIT, RESIDUAL_LIMIT),
    )
    ax_res.xaxis.set_major_locator(MultipleLocator(200))
    ax_res.yaxis.set_major_locator(MultipleLocator(2))
    bins = np.linspace(-RESIDUAL_LIMIT, RESIDUAL_LIMIT, 31)
    ax_hist.hist(pulls, bins, density=True, orientation="horizontal", color=GREY)
    y = np.linspace(-RESIDUAL_LIMIT, RESIDUAL_LIMIT, 300)
    ax_hist.plot(norm.pdf(y), y, color=BLUE, lw=1.5)
    ax_hist.tick_params(labelleft=False, labelbottom=False, bottom=False, top=False)
    ax_hist.set_xlim(left=0)
    fig.align_ylabels([ax, ax_res])
    return fig


def plot_ppc(check: PredictiveCheck, label: str) -> Figure:
    """Replicated minus observed deviance of each posterior draw, group ``label``."""
    diff = check.replicated - check.observed
    step = np.ptp(diff) / 40
    # Zero is a bin edge, so no bin mixes the two sides.
    bins = step * np.arange(np.floor(diff.min() / step), np.ceil(diff.max() / step) + 1)
    fig, ax = plt.subplots(figsize=CHECK_SIZE, layout="constrained")
    ax.hist(diff[diff < 0], bins, color=BLUE, alpha=0.75)
    ax.hist(diff[diff >= 0], bins, color=ORANGE, alpha=0.75)
    ax.axvline(0.0, color=INK, lw=1.2)
    ax.set(xlabel=r"$D(n^{\mathrm{rep}},\theta)-D(n,\theta)$", ylabel="Posterior draws")
    ax.set_ylim(top=1.2 * ax.get_ylim()[1])
    ax.text(0.05, 0.95, f"$p_B={check.p_value:.2f}$", transform=ax.transAxes, va="top")
    ax.text(0.95, 0.95, label, transform=ax.transAxes, va="top", ha="right")
    return fig


def plot_loo_pit(check: LooPitCheck, label: str) -> Figure:
    """LOO-PIT Delta-ECDF of the group ``label``, without residuals against energy.

    The goodness-of-fit checks of the thesis do not point to the energy of a
    local excess (decided 2026-12-24).
    """
    pit = np.sort(check.pit)
    u = np.linspace(0.0, 1.0, 501)
    delta = np.searchsorted(pit, u, side="right") / pit.size - u
    half = norm.ppf(0.975) * np.sqrt(u * (1 - u) / pit.size)
    fig, ax = plt.subplots(figsize=CHECK_SIZE, layout="constrained")
    ax.fill_between(u, -half, half, color=GREY, alpha=0.6, lw=0)
    ax.axhline(0.0, color=INK, lw=0.8)
    ax.step(u, delta, where="post", color=BLUE, lw=1.8, label=label)
    limit = 1.45 * max(np.abs(delta).max(), half.max())
    ax.set(
        xlabel="$u$", ylabel=r"$\mathrm{ECDF}(u)-u$", xlim=(0, 1), ylim=(-limit, limit)
    )
    ax.text(0.05, 0.95, f"$p={check.p_value:.2f}$", transform=ax.transAxes, va="top")
    ax.legend(loc="upper right", handlelength=1.0, handletextpad=0.5, borderaxespad=0.3)
    return fig


def plot_corner(posterior: Any, stan_data: Mapping[str, Any]) -> Figure:
    """Joint posterior of the parameters; the priors are drawn on the diagonal.

    The contours hold 68% and 95% of the draws; the dashed lines mark the
    median and the 68% interval. Each axis covers the central 99.8% of the
    draws, so a prior much wider than the posterior looks flat.
    """
    names = list(PARAMETERS)
    units = np.array([PARAMETERS[name][1] for name in names])
    draws = posterior_draws(posterior, names).reshape(-1, len(names)) / units
    fig = corner.corner(
        draws,
        bins=30,
        smooth=1.0,
        range=[0.998] * len(names),
        levels=(0.68, 0.95),
        labels=[PARAMETERS[name][0] for name in names],
        quantiles=(0.16, 0.5, 0.84),
        color=BLUE,
        plot_datapoints=False,
        fill_contours=True,
        hist_kwargs={"density": True, "lw": 1.6},
        label_kwargs={"fontsize": 19},
        labelpad=0.12,
        max_n_ticks=3,
        fig=plt.figure(figsize=(13, 13)),
    )
    means = np.concatenate(
        [stan_data["log_rate_prior_mean"], stan_data["log_shape_prior_mean"]]
    )
    sds = np.concatenate(
        [stan_data["log_rate_prior_sd"], stan_data["log_shape_prior_sd"]]
    )
    diagonal = np.array(fig.axes).reshape(len(names), len(names)).diagonal()
    for ax, name, unit in zip(diagonal, names, units, strict=True):
        k = BACKGROUND_PARAMETERS.index(name)
        x = np.linspace(*ax.get_xlim(), 200)
        prior = lognorm(s=sds[k], scale=np.exp(means[k]) / unit)
        ax.plot(x, prior.pdf(x), color=ORANGE, lw=2)
    handles = [
        plt.Line2D([], [], color=BLUE, lw=1.6, label="Posterior"),
        plt.Line2D([], [], color=ORANGE, lw=2, label="Prior"),
    ]
    fig.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.95, 0.95), fontsize=22
    )
    return fig


def draw_group(config: AnalysisConfig, group: str, outdir: Path) -> list[Path]:
    """Draw the four figures of one group and return their paths."""
    fit_dir = background_fit_dir(config, group)
    summary = load_background_fit(fit_dir)
    stan_data = load_stan_data(fit_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    posterior = open_background_posterior(fit_dir)
    label = GROUP_LABELS.get(group_slug(group), group)
    try:
        with plt.rc_context(STYLE):
            deviance = background_predictive_checks(posterior, stan_data)["deviance"]
            check = background_loo_pit(posterior, stan_data)
            figures = {
                "bkgfit": plot_fit(summary, posterior),
                "ppc": plot_ppc(deviance, label),
                "loo-pit": plot_loo_pit(check, label),
                "corner": plot_corner(posterior, stan_data),
            }
            for name, fig in figures.items():
                path = outdir / f"{name}-{group_slug(group)}.pdf"
                fig.savefig(path)
                plt.close(fig)
                paths.append(path)
    finally:
        posterior.close()
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """Draw the figures of the requested groups."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    parser.add_argument("--groups", nargs="+", help="Groups to draw (default: all).")
    parser.add_argument("--outdir", type=Path, default=Path("plots/ch4"))
    args = parser.parse_args(argv)
    # fontTools warns about the dates of the embedded fonts: harmless.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    config = load_analysis_config(args.config)
    print(f"fits: {config.paths.data_root}")
    groups = load_background_groups(config)
    for group in resolve_background_groups(args.groups, groups):
        for path in draw_group(config, group, args.outdir):
            print(path)


if __name__ == "__main__":
    main()
