# Copyright (C) 2026 Francesco Borra
#

r"""Bias and coverage of the signal fit on pseudo-experiments with a signal.

At every mass the script draws pseudo-experiments in the signal window from
``B_hat + R_inj * S`` and fits each one on the grid with ``B_hat`` fixed. The
injected rates are multiples (``--multiples``) of the median 90% limit on
background-only pseudo-experiments, computed first at the same mass. For every
mass and rate it reports:

- the bias, the mean over the pseudo-experiments of the posterior median minus
  the injected rate;
- the pull, the same difference divided by half of the central 68% interval;
- the coverage of the upper limit and of the central 68% interval, the
  fraction of pseudo-experiments in which they contain the injected rate.

The signal is added after the background fit, so the test covers the second
stage only; ``absorption_test.py`` measures what the background fit absorbs.
The observed counts are never used. The signal response is the nominal one,
without nuisance parameters.

Example (NERSC, from the repository root)::

    PYTHONPATH=src pixi run python3 scripts/injection_coverage.py \
        --config configs/nersc.yaml --masses 150,500,920 \
        --outdir data/v7/sensitivity/injection

``--signal-model alp`` adds dark Compton scattering; the default is absorption
only. Outputs in ``--outdir``: ``injection_per_toy.parquet``,
``injection_coverage.parquet`` and ``injection_coverage.yaml``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from bosonic_dm.config import load_analysis_config
from bosonic_dm.fitting.signal_fit import rate_posterior_quantiles
from bosonic_dm.fitting.signal_template import SignalWindow, build_signal_window
from bosonic_dm.pipeline.sensitivity import (
    add_signal_arguments,
    check_signal_arguments,
    load_signal_inputs,
    parse_masses,
    signal_kwargs,
    usable_masses,
)
from bosonic_dm.stats import bayesian_efficiency
from bosonic_dm.yaml_io import write_yaml

logger = logging.getLogger("injection_coverage")

HALF_WIDTH_KEV = 12.5


def parse_multiples(text: str) -> tuple[float, ...]:
    """Parse a comma-separated list of positive numbers."""
    multiples = tuple(float(item) for item in text.split(","))
    if min(multiples) <= 0:
        msg = "The multiples of the limit must be positive."
        raise argparse.ArgumentTypeError(msg)
    return multiples


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    parser.add_argument(
        "--masses", type=parse_masses, required=True, help="e.g. 150,500,920."
    )
    parser.add_argument(
        "--multiples",
        type=parse_multiples,
        default=(1.0, 3.0),
        help="Injected rates, in units of the median expected limit.",
    )
    add_signal_arguments(parser)
    parser.add_argument("--n-toys", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--credibility", type=float, default=0.9)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args(argv)
    check_signal_arguments(parser, args)
    return args


def fit_toys(
    window: SignalWindow,
    rate: float,
    n_toys: int,
    seed: Sequence[int],
    credibility: float,
) -> pl.DataFrame:
    """Draw pseudo-experiments with a signal ``rate`` and fit each one.

    Parameters
    ----------
    window
        Signal window at one mass; its observed counts are not used.
    rate
        Injected rate in counts/(kg yr); 0 for background only.
    n_toys
        Number of pseudo-experiments.
    seed
        Entropy words of the random stream.
    credibility
        Credibility of the upper limit.

    Returns
    -------
    polars.DataFrame
        Columns ``toy``, ``q16``, ``median``, ``q84`` and ``upper_limit``.
    """
    b_hat = window.stacked("b_hat").astype(float)
    template = window.stacked("signal_template")
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    counts = rng.poisson(b_hat + rate * template, size=(n_toys, *b_hat.shape))
    quantiles = rate_posterior_quantiles(
        counts,
        b_hat,
        template,
        window.stacked("use_bin"),
        (0.16, 0.5, 0.84, credibility),
    )
    return pl.DataFrame(
        {
            "toy": np.arange(n_toys),
            **dict(
                zip(("q16", "median", "q84", "upper_limit"), quantiles.T, strict=True)
            ),
        }
    )


def summarize_toys(toys: pl.DataFrame, rate: float) -> dict[str, float]:
    """Bias, pull and coverage of the fits at one injected rate."""
    q16, median, q84, upper = (
        toys[name].to_numpy() for name in ("q16", "median", "q84", "upper_limit")
    )
    n_toys = len(toys)
    pull = (median - rate) / (0.5 * (q84 - q16))
    limit = bayesian_efficiency(int((upper >= rate).sum()), n_toys)
    central = bayesian_efficiency(int(((q16 <= rate) & (rate <= q84)).sum()), n_toys)
    return {
        "relative_bias": float(median.mean() / rate - 1),
        "relative_bias_error": float(median.std(ddof=1) / np.sqrt(n_toys) / rate),
        "relative_sd": float(median.std(ddof=1) / rate),
        "pull_mean": float(pull.mean()),
        "pull_sd": float(pull.std(ddof=1)),
        "limit_coverage": limit[0],
        "limit_coverage_error": limit[1],
        "central68_coverage": central[0],
        "central68_coverage_error": central[1],
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run the injection test and write its outputs."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    inputs = load_signal_inputs(
        load_analysis_config(args.config), **signal_kwargs(args)
    )
    ranges = {
        name: (float(e.energies_keV[0]), float(e.energies_keV[-1]))
        for name, e in inputs.group_efficiencies.items()
    }
    masses = usable_masses(args.masses, inputs.backgrounds, ranges, HALF_WIDTH_KEV)
    if masses.size == 0:
        msg = "No mass left to analyse."
        raise SystemExit(msg)

    rows: list[dict[str, Any]] = []
    per_toy: list[pl.DataFrame] = []
    for mass in masses.tolist():
        window = build_signal_window(
            mass,
            inputs.backgrounds,
            half_width_keV=HALF_WIDTH_KEV,
            **inputs.window_options,
        )

        def fit(
            rate: float,
            multiple: float,
            window: SignalWindow = window,
            mass: float = mass,
        ) -> pl.DataFrame:
            seed = [args.seed, round(mass * 1000), round(multiple * 1000)]
            return fit_toys(window, rate, args.n_toys, seed, args.credibility)

        expected_limit = float(fit(0.0, 0.0)["upper_limit"].median())
        for multiple in args.multiples:
            rate = multiple * expected_limit
            toys = fit(rate, multiple)
            row = {
                "mass_keV": mass,
                "multiple": multiple,
                "injected_rate": rate,
                **summarize_toys(toys, rate),
            }
            rows.append(row)
            per_toy.append(
                toys.with_columns(
                    pl.lit(mass).alias("mass_keV"), pl.lit(multiple).alias("multiple")
                )
            )
            logger.info(
                "%g keV, R = %.3g (%g x limit): bias %+.2f +- %.2f %%, spread %.1f %%, "
                "pull %+.3f / %.3f, coverage %.2f +- %.2f %% (limit), "
                "%.2f +- %.2f %% (68%% interval).",
                mass,
                rate,
                multiple,
                100 * row["relative_bias"],
                100 * row["relative_bias_error"],
                100 * row["relative_sd"],
                row["pull_mean"],
                row["pull_sd"],
                100 * row["limit_coverage"],
                100 * row["limit_coverage_error"],
                100 * row["central68_coverage"],
                100 * row["central68_coverage_error"],
            )

    args.outdir.mkdir(parents=True, exist_ok=True)
    pl.concat(per_toy).write_parquet(args.outdir / "injection_per_toy.parquet")
    pl.DataFrame(rows).write_parquet(args.outdir / "injection_coverage.parquet")
    write_yaml(
        {
            "rate_units": "counts / (kg yr)",
            "estimator": "posterior median, fixed B_hat, nominal signal response",
            "n_toys": args.n_toys,
            "seed": args.seed,
            "credibility": args.credibility,
            "half_width_keV": HALF_WIDTH_KEV,
            "inputs": {
                "config": str(args.config),
                **inputs.provenance,
                "background_fit_dirs": {
                    name: str(path) for name, path in inputs.fit_dirs.items()
                },
            },
            "results": rows,
        },
        args.outdir / "injection_coverage.yaml",
    )
    logger.info("Outputs in %s.", args.outdir)


if __name__ == "__main__":
    main()
