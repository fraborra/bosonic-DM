# Copyright (C) 2026 Francesco Borra
#

r"""PDF figure of the signal fit of one toy at one mass, for the thesis.

No refit: the limit is the one of the Stan scan, read from
``stan_per_toy.parquet`` in ``--limits-dir`` (output of
``stan_grid_comparison.py --compare-only``). The toy is drawn again from
``B_hat`` with the seed of the scan. By default it is the toy whose limit is
closest to the median at that mass.

One panel per group: counts of the toy, ``B_hat`` and ``B_hat + R90 S``, with
the nominal template ``S``. The observed counts are never drawn.

Two checks run before the figure is written. The input files must have the
SHA-256 recorded with the fits, and the grid limit of the toy, computed again
with the systematic uncertainties of the scan, must equal the saved one: this
fails if the toy, the window or the efficiencies differ from those of the scan.

Example, on the Mac with the files copied from NERSC::

    PYTHONPATH=src pixi run python3 scripts/thesis_window_fit.py \
        --data-root _out/ch4_nersc/data/v7 --signal-model alp \
        --limits-dir _out/ch4_nersc/data/v7/sensitivity/stan_alp_syst_all
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator

from bosonic_dm.config import AnalysisConfig, load_analysis_config
from bosonic_dm.fitting.sensitivity import (
    draw_background_toys,
    expected_limits,
    stack_backgrounds,
    window_slice,
)
from bosonic_dm.fitting.signal_template import SignalWindow, build_signal_window
from bosonic_dm.fitting.stan_utils import sha256_file
from bosonic_dm.fitting.systematics import load_signal_systematics
from bosonic_dm.pipeline.sensitivity import SignalInputs, load_signal_inputs
from bosonic_dm.yaml_io import read_yaml

logger = logging.getLogger("thesis_window_fit")

# Palette and rcParams of thesis_background_figures.py: B_hat is red there too.
BLUE, RED = "#0077BB", "#CC3311"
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
    "legend.fontsize": 17,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
}
#: Names of the groups in the thesis, where they differ from the config.
GROUP_LABELS = {"ICPC group1": "ICPC 1", "ICPC group2": "ICPC 2", "COAX": "Coax"}
#: Largest relative difference between the grid limit of the toy and the saved one.
GRID_RTOL = 1e-4


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/nersc.yaml"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Directory with background_fits/ and dictionaries/, if not the one of "
        "the config.",
    )
    parser.add_argument(
        "--limits-dir", type=Path, required=True, help="Output of the Stan scan."
    )
    parser.add_argument("--signal-model", default="alp")
    parser.add_argument(
        "--systematics", type=Path, default=Path("configs/signal_systematics.yaml")
    )
    parser.add_argument("--mass", type=float, default=500.0, help="DM mass [keV].")
    parser.add_argument(
        "--toy",
        type=int,
        default=None,
        help="Toy to draw; default the one with the limit closest to the median.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def with_data_root(config: AnalysisConfig, data_root: Path | None) -> AnalysisConfig:
    """Config that reads the fits and the efficiencies under ``data_root``."""
    if data_root is None:
        return config
    paths = replace(
        config.paths, data_root=data_root, dictionaries_root=data_root / "dictionaries"
    )
    return replace(config, paths=paths)


def check_files(
    inputs: SignalInputs, eres_path: Path, recorded: Mapping[str, Any]
) -> None:
    """Compare the input files with the SHA-256 recorded with the fits.

    Raises
    ------
    SystemExit
        If a file differs.
    """
    pairs = {
        "efficiency tables": (
            [sha256_file(path) for path in inputs.efficiency_tables],
            list(recorded["efficiency_tables"]),
        ),
        "rate table": (sha256_file(inputs.rate_table), recorded["rate_table"]),
        "resolution": (sha256_file(eres_path), recorded["eres_dict"]),
        "backgrounds": (
            {name: dict(b.files_sha256) for name, b in inputs.backgrounds.items()},
            {name: dict(files) for name, files in recorded["backgrounds"].items()},
        ),
    }
    different = [name for name, (ours, theirs) in pairs.items() if ours != theirs]
    if different:
        msg = f"Not the files used by the fits: {different}."
        raise SystemExit(msg)


def pick_toy(per_toy: pl.DataFrame, mass_keV: float, toy: int | None) -> dict[str, Any]:
    """Row of the toy to draw: ``toy``, or the one closest to the median limit.

    Raises
    ------
    SystemExit
        If the mass or the toy is not in the table, or its fit failed.
    """
    table = per_toy.filter(
        ((pl.col("mass_keV") - mass_keV).abs() < 1e-6) & pl.col("passed")
    )
    if table.is_empty():
        msg = f"No fit at {mass_keV:g} keV."
        raise SystemExit(msg)
    median = float(table["r90_stan"].median())
    if toy is None:
        distance = (pl.col("r90_stan") - median).abs()
        row = table.sort(distance, "toy").row(0, named=True)
    else:
        chosen = table.filter(pl.col("toy") == toy)
        if chosen.is_empty():
            msg = f"No good fit of toy {toy} at {mass_keV:g} keV."
            raise SystemExit(msg)
        row = chosen.row(0, named=True)
    return {**row, "median": median}


def plot_window(window: SignalWindow, rate: float) -> Figure:
    """Counts, ``B_hat`` and ``B_hat + rate S``, one panel per group."""
    edges = window.bin_edges
    centres = 0.5 * (edges[:-1] + edges[1:])
    names = window.group_names
    n_rows = len(names) // 2 + 1
    fig, axes = plt.subplots(n_rows, 2, figsize=(11, 3.3 * n_rows), sharex=True)
    fig.subplots_adjust(hspace=0.07, wspace=0.14)
    panels = axes.ravel()
    for ax, name in zip(panels, names, strict=False):
        group = window.groups[name]
        total = group.b_hat + rate * group.signal_template
        error = np.sqrt(group.counts)
        ax.fill_between(
            edges,
            np.append(group.b_hat, group.b_hat[-1]),
            np.append(total, total[-1]),
            step="post",
            color=BLUE,
            alpha=0.25,
            lw=0,
        )
        ax.stairs(
            total, edges, baseline=None, color=BLUE, lw=2, label=r"$\hat{B}+R_{90}\,S$"
        )
        ax.stairs(
            group.b_hat, edges, baseline=None, color=RED, lw=2, label=r"$\hat{B}$"
        )
        ax.errorbar(
            centres,
            group.counts,
            yerr=error,
            fmt="o",
            ms=4,
            color=INK,
            elinewidth=1,
            label="Pseudo-data",
        )
        low = float((group.counts - error).min())
        high = float(max((group.counts + error).max(), total.max()))
        # Headroom for the name of the group.
        ax.set_ylim(max(0.0, low - 0.05 * (high - low)), high + 0.22 * (high - low))
        ax.set_xlim(edges[0], edges[-1])
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        label = GROUP_LABELS.get(name, name)
        ax.text(0.03, 0.94, label, transform=ax.transAxes, va="top")
    width = edges[1] - edges[0]
    unit = "keV" if np.isclose(width, 1) else f"{width:g} keV"
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Counts / {unit}")
    fig.align_ylabels(axes[:, 0])
    # The last panel of each column carries the energy axis.
    for ax in panels[len(names) - 2 : len(names)]:
        ax.set_xlabel("Energy (keV)")
        ax.tick_params(labelbottom=True)
    for ax in panels[len(names) :]:
        ax.axis("off")
    handles, labels = panels[0].get_legend_handles_labels()
    # Pseudo-data first; the curves were drawn from the top one down.
    panels[len(names)].legend(handles[::-1], labels[::-1], loc="center")
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Draw the toy, check it against the scan and write the figure."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    args = parse_args(argv)
    record = read_yaml(args.limits_dir / "expected_limits.yaml")
    settings = record["fit_settings"]
    if settings["signal_model"] != args.signal_model:
        msg = f"The scan is for {settings['signal_model']}, not {args.signal_model}."
        raise SystemExit(msg)
    systematics = load_signal_systematics(args.systematics)
    if systematics.record() != settings["systematics"]:
        msg = f"The scan used other uncertainties than {args.systematics}."
        raise SystemExit(msg)

    config = with_data_root(load_analysis_config(args.config), args.data_root)
    inputs = load_signal_inputs(
        config, selection=settings["selection"], signal_model=args.signal_model
    )
    eres_path = config.paths.inputs_root / "dictionaries" / "eres_dict.yaml"
    check_files(inputs, eres_path, settings["sha256"])

    per_toy = pl.read_parquet(args.limits_dir / "stan_per_toy.parquet")
    chosen = pick_toy(per_toy, args.mass, args.toy)
    rate = float(chosen["r90_stan"])

    options = {
        **inputs.window_options,
        "half_width_keV": settings["half_width_keV"],
        "exposure_key": settings["exposure_key"],
    }
    edges, b_hat = stack_backgrounds(inputs.backgrounds)
    toy = draw_background_toys(b_hat, 1, settings["seed"], first_toy=chosen["toy"])
    grid = expected_limits(
        [args.mass],
        inputs.backgrounds,
        base_seed=settings["seed"],
        credibility=settings["credibility"],
        n_bootstrap=2,
        toys=toy,
        systematics=systematics,
        **options,
    )
    again = float(grid.per_toy["r90"][0])
    if abs(again / chosen["r90"] - 1) > GRID_RTOL:
        msg = (
            f"Grid limit of toy {chosen['toy']}: {again:.6g} now, "
            f"{chosen['r90']:.6g} in the scan. The toy or the window differ."
        )
        raise SystemExit(msg)

    window = build_signal_window(args.mass, inputs.backgrounds, **options)
    window = window.with_counts(toy[0][:, window_slice(edges, window.bin_edges)])
    logger.info(
        "Toy %d at %g keV: R90 = %.4g /(kg yr) with Stan, %.4g on the grid; "
        "median of the scan %.4g.",
        chosen["toy"],
        args.mass,
        rate,
        again,
        chosen["median"],
    )
    for name, group in window.groups.items():
        logger.info(
            "%-12s signal at R90 %5.1f counts, FWHM %.2f keV, B_hat %6.1f /bin, "
            "largest bin of the peak +%.1f",
            name,
            rate * group.signal_template.sum(),
            group.fwhm_keV,
            group.b_hat.mean(),
            rate * group.signal_template.max(),
        )
    logger.info(
        "Signal at R90, all groups: %.1f counts.",
        rate * window.stacked("signal_template").sum(),
    )

    output = args.output or Path(f"plots/ch4/window-fit-{args.mass:g}keV.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig = plot_window(window, rate)
        fig.savefig(output, dpi=150)
    plt.close(fig)
    logger.info("Figure written to %s.", output)


if __name__ == "__main__":
    main()
