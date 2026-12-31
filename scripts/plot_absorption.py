# Copyright (C) 2026 Francesco Borra
#

r"""Figure of the absorption test: injected peak on the fitted background.

No refit. At one mass, summed over the detector groups, from the fits saved by
``scripts/absorption_test.py fit``. Upper panel: the constructed spectrum
``B_0 + injected`` with ``B_0`` and ``B_inj``. Lower panel: ``B_inj - B_0``, too
small to be seen above. Observed counts are not drawn.

Example, from the repository root on NERSC::

    PYTHONPATH=src pixi run python3 scripts/plot_absorption.py \
        --config configs/nersc.yaml --mass 400

writes ``plots/ch4/absorption-400keV.pdf``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from absorption_test import absorption_fit_dir, compare_group, mass_label
from matplotlib.figure import Figure
from thesis_background_figures import BLUE, INK, ORANGE, STYLE

from bosonic_dm.config import AnalysisConfig, load_analysis_config
from bosonic_dm.pipeline.background import load_background_groups
from bosonic_dm.yaml_io import read_yaml

logger = logging.getLogger("plot_absorption")


@dataclass(frozen=True)
class WindowTotals:
    """Counts per window bin, summed over the groups; masked bins are NaN."""

    edges: np.ndarray
    injected: np.ndarray
    b0: np.ndarray
    b_inj: np.ndarray

    @property
    def shift(self) -> np.ndarray:
        """Injected counts absorbed by the background, per bin."""
        return self.b_inj - self.b0


def window_totals(
    config: AnalysisConfig, groups: Sequence[str], mass_keV: float
) -> WindowTotals:
    """Sum the window arrays of ``compare_group`` over the groups.

    A missing fit is an error: the sum would not match the total of
    ``absorption_test.yaml``.
    """
    edges: np.ndarray | None = None
    totals: dict[str, np.ndarray] = {}
    for group in groups:
        item = compare_group(config, group, mass_keV)
        if item is None:
            msg = f"No injected fit for {group} at {mass_keV:g} keV."
            raise FileNotFoundError(msg)
        arrays = item[1]
        record = read_yaml(
            absorption_fit_dir(config, group, mass_keV) / "summary.yaml"
        )["provenance"]["absorption_test"]["injection"]
        group_edges = np.asarray(record["window_edges_keV"], dtype=float)
        if edges is not None and not np.allclose(edges, group_edges):
            msg = f"The window of {group} differs from that of the other groups."
            raise ValueError(msg)
        edges = group_edges
        for key in ("injected", "b0", "b_inj"):
            values = np.where(arrays["use_bin"], arrays[key], np.nan)
            totals[key] = totals[key] + values if key in totals else values
    if edges is None:
        msg = "No detector group to draw."
        raise ValueError(msg)
    return WindowTotals(edges=edges, **totals)


def plot_window(window: WindowTotals) -> Figure:
    """Injected peak on the background, and the absorbed counts below."""
    edges, shift = window.edges, window.shift
    spectrum = window.b0 + window.injected
    width = float(edges[1] - edges[0])
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(8, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
    )
    top.stairs(
        spectrum,
        edges,
        baseline=None,
        color=BLUE,
        lw=2,
        label=r"$n^{\mathrm{inj}}=\hat{B}+s^{\mathrm{inj}}$",
    )
    top.stairs(window.b0, edges, baseline=None, color=INK, lw=2, label=r"$\hat{B}$")
    top.stairs(
        window.b_inj,
        edges,
        baseline=None,
        color=ORANGE,
        lw=2,
        ls=(0, (4, 2)),
        label=r"$\hat{B}^{\mathrm{inj}}$",
    )
    low, high = np.nanmin(window.b0), np.nanmax(spectrum)
    top.set_ylim(low - 0.12 * (high - low), high + 0.12 * (high - low))
    top.set_ylabel(f"Counts / ({width:g} keV)")
    top.legend(loc="upper right")

    bottom.stairs(shift, edges, color=ORANGE, fill=True, alpha=0.85)
    bottom.axhline(0.0, color=INK, lw=1)
    bottom.set_xlim(edges[0], edges[-1])
    bottom.set_ylim(min(0.0, 1.4 * np.nanmin(shift)), 1.6 * np.nanmax(shift))
    bottom.set_xlabel("Energy (keV)")
    bottom.set_ylabel(r"$\hat{B}^{\mathrm{inj}}-\hat{B}$")
    fig.align_ylabels()
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mass", type=float, default=400.0)
    parser.add_argument("--outdir", type=Path, default=Path("plots/ch4"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_analysis_config(args.config)
    groups = list(load_background_groups(config))
    window = window_totals(config, groups, args.mass)
    injected, absorbed = np.nansum(window.injected), np.nansum(window.shift)
    logger.info(
        "%g keV, %d groups: injected %.0f counts, change of B_hat %.2f, fraction %.4f",
        args.mass,
        len(groups),
        injected,
        absorbed,
        absorbed / injected,
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    path = args.outdir / f"absorption-{mass_label(args.mass)}.pdf"
    with plt.rc_context(STYLE):
        fig = plot_window(window)
        fig.savefig(path)
    plt.close(fig)
    logger.info("Written %s", path)


if __name__ == "__main__":
    main()
