# Copyright (C) 2026 Francesco Borra
#

# ruff: noqa: T201
r"""Energy-scale check: position of the masked gamma lines in the data.

The lines are left out of the background fit, so their energies are known and
their positions are free to test the energy scale. Around each line the counts
of every group are described by

    n_i ~ Poisson(b_g * B_hat_i + A_g * P_i(E_line + shift, FWHM_g)),

with a free background scale ``b_g`` and amplitude ``A_g`` per group, and one
``shift`` common to all groups. The width is the group FWHM of the signal model.
The result is ``shift`` = measured minus literature energy, with the error where
the profile likelihood rises by 0.5.

It reads only ``bhat.parquet`` of each saved fit, and only the counts around the
listed lines. No refit of the background. The semi-coaxial group is left out by
default: its lines have too few counts.

Example, from the repository root on NERSC::

    PYTHONPATH=src pixi run python3 scripts/gamma_line_positions.py \
        --config configs/nersc.yaml --output data/v7/systematics/line_positions.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from dbetto import Props
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2, norm

from bosonic_dm.config import load_analysis_config
from bosonic_dm.fitting.signal_template import group_fwhm
from bosonic_dm.pipeline.background import group_slug, load_background_groups
from bosonic_dm.yaml_io import write_yaml

FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))

#: Literature energy [keV] of the tested lines -> neighbours fitted with them.
#: Pb-212 at 238.6 keV is left out: it is unreliable in the production too
#: (author, 2026-12-24).
LINES_KEV: dict[float, tuple[float, ...]] = {
    351.932: (),  # Pb-214
    911.204: (),  # Ac-228
    968.971: (964.766,),  # Ac-228, with Ac-228
}
DEFAULT_GROUPS = ("ICPC group1", "ICPC group2", "BEGe", "PPC")
MAX_SHIFT_KEV = 1.5


@dataclass(frozen=True)
class LineWindow:
    """Counts and background of one group around one line."""

    low: np.ndarray
    high: np.ndarray
    counts: np.ndarray
    b_hat: np.ndarray
    sigma: float


def bin_probabilities(window: LineWindow, energy: float) -> np.ndarray:
    """Probability of a Gaussian peak at ``energy`` in each bin."""
    return norm.cdf(window.high, energy, window.sigma) - norm.cdf(
        window.low, energy, window.sigma
    )


def cut_window(
    table: pl.DataFrame, energy: float, half_width: float, fwhm: float
) -> LineWindow:
    """Bins of a ``bhat.parquet`` table that overlap the line window."""
    cut = table.filter(
        (pl.col("bin_hi_keV") > energy - half_width)
        & (pl.col("bin_lo_keV") < energy + half_width)
    )
    low, high, counts, b_hat = (
        cut[name].to_numpy().astype(float)
        for name in ("bin_lo_keV", "bin_hi_keV", "counts", "B_hat")
    )
    return LineWindow(low, high, counts, b_hat, fwhm * FWHM_TO_SIGMA)


def fit_amplitudes(
    window: LineWindow, energy: float, neighbours: Sequence[float], shift: float
) -> tuple[float, float]:
    """Minimum of ``-ln L`` at fixed ``shift``, and the counts in the main line."""
    shapes = np.array(
        [window.b_hat]
        + [bin_probabilities(window, line + shift) for line in (energy, *neighbours)]
    )

    # Every component in units of the observed counts, so that the parameters are
    # of order one: the likelihood is convex, but the minimizer needs the scaling.
    total = max(window.counts.sum(), 1.0)
    scale = np.append(window.b_hat.sum() / total, np.full(1 + len(neighbours), 1.0))
    shapes[0] /= scale[0]
    shapes[1:] *= total

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        expected = np.clip(theta @ shapes, 1e-9, None)
        # Difference from the saturated model: small numbers, better precision.
        ratio = np.where(window.counts > 0, window.counts / expected, 1.0)
        value = np.sum(expected - window.counts + window.counts * np.log(ratio))
        return float(value), shapes @ (1 - window.counts / expected)

    start = np.array([0.8, 0.1] + [0.01] * len(neighbours))
    result = minimize(
        objective,
        start,
        jac=True,
        bounds=[(1e-3, None)] + [(0.0, None)] * (1 + len(neighbours)),
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-7, "maxiter": 1000},
    )
    return float(result.fun), float(result.x[1] * total)


def fit_shift(
    windows: Mapping[str, LineWindow], energy: float, neighbours: Sequence[float] = ()
) -> dict[str, object]:
    """Fit one shift common to all ``windows``.

    Returns the shift and its error in keV, and the counts in the line per group.
    The error is ``nan`` if the likelihood does not rise by 0.5 within
    ``MAX_SHIFT_KEV``.
    """

    def profile(shift: float) -> float:
        return sum(
            fit_amplitudes(window, energy, neighbours, shift)[0]
            for window in windows.values()
        )

    # Coarse scan first: the profile can have local minima on fluctuations.
    grid = np.linspace(-MAX_SHIFT_KEV, MAX_SHIFT_KEV, 61)
    start = grid[np.argmin([profile(shift) for shift in grid])]
    step = grid[1] - grid[0]
    best = minimize_scalar(
        profile,
        bounds=(start - step, start + step),
        method="bounded",
        options={"xatol": 1e-4},
    )

    def rise(shift: float) -> float:
        return profile(shift) - best.fun - 0.5

    sides = []
    for edge in (best.x - MAX_SHIFT_KEV, best.x + MAX_SHIFT_KEV):
        if rise(edge) > 0:
            sides.append(abs(brentq(rise, best.x, edge, xtol=1e-4) - best.x))
        else:
            sides.append(float("nan"))
    return {
        "shift_keV": float(best.x),
        "error_keV": float(np.mean(sides)),
        "line_counts": {
            name: fit_amplitudes(window, energy, neighbours, best.x)[1]
            for name, window in windows.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Fit every line, print a table and optionally write a YAML record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    parser.add_argument(
        "--fits-dir",
        type=Path,
        help="Folder with one background fit per group "
        "(default: background_fits of the data root in the config).",
    )
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    parser.add_argument("--half-width", type=float, default=5.0, help="[keV]")
    parser.add_argument("--output", type=Path, help="YAML record (optional).")
    args = parser.parse_args(argv)

    config = load_analysis_config(args.config)
    fits_dir = args.fits_dir or config.paths.data_root / "background_fits"
    groups_dict = load_background_groups(config)
    eres_dict = Props.read_from(
        str(config.paths.inputs_root / "dictionaries" / "eres_dict.yaml")
    )
    tables = {
        name: pl.read_parquet(fits_dir / group_slug(name) / "bhat.parquet")
        for name in args.groups
    }

    print(f"fits: {fits_dir}   window: +-{args.half_width:g} keV")
    print("line (keV)   measured - literature (keV)   counts   groups agree (p)")
    record: dict[str, object] = {}
    for energy, neighbours in LINES_KEV.items():
        windows = {
            name: cut_window(
                table,
                energy,
                args.half_width,
                group_fwhm(eres_dict, groups_dict[name], energy)[0],
            )
            for name, table in tables.items()
        }
        common = fit_shift(windows, energy, neighbours)
        single = {
            name: fit_shift({name: window}, energy, neighbours)
            for name, window in windows.items()
        }
        shifts = np.array([fit["shift_keV"] for fit in single.values()])
        errors = np.array([fit["error_keV"] for fit in single.values()])
        valid = np.isfinite(errors)
        pulls = (shifts[valid] - common["shift_keV"]) / errors[valid]
        p_groups = (
            float(chi2.sf(np.sum(pulls**2), valid.sum() - 1))
            if valid.sum() > 1
            else float("nan")
        )
        counts = sum(common["line_counts"].values())
        print(
            f"{energy:9.3f}      {common['shift_keV']:+.3f} +- "
            f"{common['error_keV']:.3f} {counts:21.0f} {p_groups:12.2f}"
        )
        for name, fit in single.items():
            print(
                f"   {name:12s} {fit['shift_keV']:+.2f} +- {fit['error_keV']:.2f}"
                f"   {fit['line_counts'][name]:.0f} counts"
            )
        record[f"{energy:.3f}"] = {
            **common,
            "neighbours_keV": list(neighbours),
            "groups_p_value": p_groups,
            "single_groups": single,
        }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(
            {
                "fits_dir": str(fits_dir),
                "groups": list(args.groups),
                "half_width_keV": args.half_width,
                "lines": record,
            },
            args.output,
        )
        print(f"written: {args.output}")


if __name__ == "__main__":
    main()
