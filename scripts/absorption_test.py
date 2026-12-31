# Copyright (C) 2026 Francesco Borra
#

r"""Absorption test: how much of an injected DM peak the background fit eats.

``B_hat`` comes from the background fit over the whole spectrum. If the data
held a real DM peak, the background model could absorb part of it, ``B_hat``
in the signal window would rise and the observed limit would be too strong.
This script injects a known signal into the observed spectrum of one group,
refits the background with the pipeline settings, and compares ``B_hat`` in
the window with and without the injection.

Two subcommands:

``fit``
    One background refit, saved with ``save_background_fit`` in
    ``<data_root>/absorption/<mass>keV/<group>/`` (injected) or
    ``<data_root>/absorption/null/<group>/`` (``--null``: the same data, no
    injection, another seed; it measures the Monte Carlo noise of ``B_hat``).
    ``round(R_inj * S_g)`` is added to the window bins, with ``S_g`` the
    window template of ``build_signal_window``. The spectrum, priors and
    fixed parameters come from the saved pipeline fit (``load_stan_data``),
    so the rate-prior centres stay those of the data without injection.
    ``--task`` picks (mass, group) or (null, group) from a SLURM array index.

``compare``
    Reads the refits and writes ``absorption_test.yaml`` with, per mass and
    group and in total, the absorbed fraction
    ``f = sum(B_inj - B_0) / sum(injected)`` over the used window bins, the
    same quantity for the null fit, the posterior sd of the window sum of
    ``B_0``, and the signal bias of the grid fit on an Asimov window
    ``B_0 + injected`` fitted with ``B_0`` and with ``B_inj``.

Blinding: only the background fit, already run on the data, is redone. The
grid fits in ``compare`` use Asimov counts, never the observed window counts.

Examples (NERSC)::

    sbatch scripts/run_absorption.sh \
        --limits data/v5/sensitivity/full/expected_limits.parquet
    PYTHONPATH=src pixi run python3 scripts/absorption_test.py compare \
        --config configs/nersc.yaml --masses 400 565 920
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dbetto
import numpy as np
import polars as pl

from bosonic_dm.config import AnalysisConfig, load_analysis_config
from bosonic_dm.fitting.background_fit import (
    STAN_FILE,
    inits_from_prefit,
    load_background_fit,
    load_stan_data,
    run_background_fit,
    save_background_fit,
    summarize_background_fit,
)
from bosonic_dm.fitting.signal_fit import rate_posterior_quantiles
from bosonic_dm.fitting.signal_template import SignalWindow, build_signal_window
from bosonic_dm.pipeline.background import (
    _resolve_prefit,
    background_fit_dir,
    group_slug,
    load_background_groups,
)
from bosonic_dm.pipeline.sensitivity import load_signal_inputs
from bosonic_dm.yaml_io import read_yaml, write_yaml

logger = logging.getLogger("absorption_test")

#: Tolerance when matching window edges to the background-fit edges [keV].
EDGE_ATOL_KEV = 1e-6
#: Tolerance when matching ``--mass`` to a row of ``expected_limits.parquet``.
MASS_ATOL_KEV = 1e-6
#: Seed offset of the null fit from the pipeline seed (same seed, same inits
#: and same data would reproduce ``B_0`` exactly).
NULL_SEED_OFFSET = 1
PRIOR_CENTRE_NOTE = (
    "The N_2nu and N_ar39 prior centres are those of the data without "
    "injection (load_stan_data); the injected counts shift the Ar39 centre "
    "by far less than its log-space prior sd."
)


@dataclass(frozen=True)
class Injection:
    """Signal added to the window bins of one group."""

    mass_keV: float
    rate: float
    rate_source: str
    window_edges: np.ndarray
    signal_template: np.ndarray
    use_bin: np.ndarray
    counts: np.ndarray


def mass_label(mass_keV: float) -> str:
    """Directory name of one mass, e.g. ``565keV``."""
    return f"{mass_keV:g}keV"


def absorption_root(config: AnalysisConfig) -> Path:
    """Root directory of the absorption-test outputs."""
    return config.paths.data_root / "absorption"


def absorption_fit_dir(
    config: AnalysisConfig, group: str, mass_keV: float | None
) -> Path:
    """Output directory of one refit; ``mass_keV=None`` is the null fit."""
    label = "null" if mass_keV is None else mass_label(mass_keV)
    return absorption_root(config) / label / group_slug(group)


def task_job(
    task: int, masses: Sequence[float], groups: Sequence[str]
) -> tuple[float | None, str]:
    """Map a job-array index to ``(mass, group)``; ``mass=None`` is a null fit.

    Indices ``0 .. len(masses) * len(groups) - 1`` are the injected fits,
    mass-major; the next ``len(groups)`` indices are the null fits.
    """
    n_injected = len(masses) * len(groups)
    if not 0 <= task < n_injected + len(groups):
        msg = (
            f"Task {task} out of range: {len(masses)} masses x {len(groups)} "
            f"groups + {len(groups)} null fits = {n_injected + len(groups)} tasks."
        )
        raise ValueError(msg)
    if task < n_injected:
        return float(masses[task // len(groups)]), groups[task % len(groups)]
    return None, groups[task - n_injected]


def limit_at_mass(limits_path: str | Path, mass_keV: float) -> float:
    """Median expected R90 at one mass from ``expected_limits.parquet``."""
    table = pl.read_parquet(limits_path)
    rows = table.filter((pl.col("mass_keV") - mass_keV).abs() <= MASS_ATOL_KEV)
    if rows.height != 1:
        msg = f"{limits_path} has {rows.height} rows at {mass_keV} keV; expected 1."
        raise ValueError(msg)
    return float(rows["r90_median"][0])


def window_slice(edges: np.ndarray, window_edges: np.ndarray) -> slice:
    """Bins of a full spectrum that make up the window."""
    start = int(np.searchsorted(edges, window_edges[0] - EDGE_ATOL_KEV))
    stop = start + len(window_edges) - 1
    if stop >= len(edges) or not np.allclose(
        edges[start : stop + 1], window_edges, rtol=0, atol=EDGE_ATOL_KEV
    ):
        msg = (
            f"Window [{window_edges[0]}, {window_edges[-1]}] keV does not match "
            "the background-fit bins."
        )
        raise ValueError(msg)
    return slice(start, stop)


def group_injection(
    window: SignalWindow, group: str, rate: float, rate_source: str
) -> Injection:
    """Expected signal counts, rounded, in the window bins of one group."""
    inputs = window.groups[group]
    template = np.asarray(inputs.signal_template, dtype=float)
    return Injection(
        mass_keV=window.mass_keV,
        rate=float(rate),
        rate_source=rate_source,
        window_edges=np.asarray(window.bin_edges, dtype=float),
        signal_template=template,
        use_bin=np.asarray(inputs.use_bin, dtype=bool),
        counts=np.round(rate * template).astype(np.int64),
    )


def inject(stan_data: Mapping[str, Any], injection: Injection) -> dict[str, Any]:
    """Return a copy of ``stan_data`` with the injected counts added."""
    data = dict(stan_data)
    counts = np.array(stan_data["counts"], dtype=np.int64)
    counts[window_slice(np.asarray(stan_data["edges"]), injection.window_edges)] += (
        injection.counts
    )
    data["counts"] = counts
    return data


def injection_record(injection: Injection) -> dict[str, Any]:
    """YAML record of an injection, read back by ``compare``."""
    return {
        "mass_keV": injection.mass_keV,
        "rate": injection.rate,
        "rate_source": injection.rate_source,
        "rate_units": "counts / (kg yr)",
        "window_edges_keV": injection.window_edges.tolist(),
        "signal_template_kg_yr": injection.signal_template.tolist(),
        "use_bin": injection.use_bin.astype(int).tolist(),
        "injected_counts": injection.counts.tolist(),
        "injected_total": int(injection.counts.sum()),
        "expected_total": float(injection.rate * injection.signal_template.sum()),
    }


def refit_group(
    config: AnalysisConfig,
    group: str,
    model: Any,
    output_dir: Path,
    *,
    seed: int,
    injection: Injection | None = None,
) -> bool:
    """Refit one group's background, with or without an injection.

    The sampler settings, prefit inits and fixed parameters are those of the
    pipeline fit in ``background_fit_dir(config, group)``.

    Returns
    -------
    bool
        Whether the refit passed its diagnostics.
    """
    reference = background_fit_dir(config, group)
    record = read_yaml(reference / "summary.yaml")
    fit_config = config.background.fit
    sampler = fit_config.sampler
    recorded_seed = (record.get("sampler") or {}).get("seed")
    if recorded_seed is not None and int(recorded_seed) != sampler.seed:
        logger.warning(
            "Pipeline fit of %s used seed %s; the config now says %d.",
            group,
            recorded_seed,
            sampler.seed,
        )

    stan_data = load_stan_data(reference)
    if injection is not None:
        stan_data = inject(stan_data, injection)
    fixed = load_background_fit(reference).fixed or None
    prefit = _resolve_prefit(
        dbetto.Props.read_from(str(fit_config.prefit_dictionary)),
        group,
        fit_config.prefit_key,
    )
    inits = inits_from_prefit(prefit, chains=sampler.chains, fixed=fixed)
    fit = run_background_fit(
        model,
        stan_data,
        seed=seed,
        chains=sampler.chains,
        iter_warmup=sampler.iter_warmup,
        iter_sampling=sampler.iter_sampling,
        inits=inits,
    )
    summary = summarize_background_fit(fit, stan_data)
    absorption: dict[str, Any] = {
        "kind": "null" if injection is None else "injected",
        "seed": int(seed),
        "reference_fit": str(reference),
        "prior_centres_note": PRIOR_CENTRE_NOTE,
    }
    if injection is not None:
        absorption["injection"] = injection_record(injection)
    save_background_fit(
        fit,
        summary,
        stan_data,
        output_dir,
        provenance={**(record.get("provenance") or {}), "absorption_test": absorption},
        stan_file=STAN_FILE,
    )
    return bool(summary.passed)


def _window_sum(values: np.ndarray, sl: slice, used: np.ndarray) -> float:
    return float(np.asarray(values)[sl][used].sum())


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def compare_group(
    config: AnalysisConfig, group: str, mass_keV: float
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Absorption numbers of one group at one mass.

    Returns ``None`` if the injected fit is missing. The second item holds the
    window arrays needed for the grid bias test.
    """
    injected_dir = absorption_fit_dir(config, group, mass_keV)
    if not (injected_dir / "summary.yaml").exists():
        logger.warning("No injected fit for %s at %g keV.", group, mass_keV)
        return None
    record = read_yaml(injected_dir / "summary.yaml")["provenance"]["absorption_test"]
    injection = record["injection"]
    window_edges = np.asarray(injection["window_edges_keV"], dtype=float)
    used = np.asarray(injection["use_bin"], dtype=bool)
    injected = np.asarray(injection["injected_counts"], dtype=float)
    n_injected = float(injected[used].sum())

    reference = load_background_fit(background_fit_dir(config, group))
    refit = load_background_fit(injected_dir)
    sl = window_slice(reference.bin_edges, window_edges)
    b0_sum = _window_sum(reference.b_hat, sl, used)
    shift = _window_sum(refit.b_hat, sl, used) - b0_sum
    draws_sum = reference.expected_counts_draws[:, sl][:, used].sum(axis=1)

    result: dict[str, Any] = {
        "passed_diagnostics": {"reference": reference.passed, "injected": refit.passed},
        "injected_counts": n_injected,
        "expected_signal_counts": float(
            injection["rate"]
            * np.asarray(injection["signal_template_kg_yr"])[used].sum()
        ),
        "b0_window_sum": b0_sum,
        "b0_window_sum_posterior_sd": float(np.std(draws_sum, ddof=1)),
        "shift_injected": shift,
        "absorbed_fraction": _ratio(shift, n_injected),
    }
    arrays = {
        "b0": reference.b_hat[sl],
        "b_inj": refit.b_hat[sl],
        "template": np.asarray(injection["signal_template_kg_yr"], dtype=float),
        "use_bin": used,
        "injected": injected,
    }

    null_dir = absorption_fit_dir(config, group, None)
    if (null_dir / "summary.yaml").exists():
        null = load_background_fit(null_dir)
        null_shift = _window_sum(null.b_hat, sl, used) - b0_sum
        result["passed_diagnostics"]["null"] = null.passed
        result["shift_null"] = null_shift
        result["null_fraction"] = _ratio(null_shift, n_injected)
        result["absorbed_fraction_vs_null"] = _ratio(shift - null_shift, n_injected)
    else:
        logger.warning("No null fit for %s.", group)
    result["posterior_sd_fraction"] = _ratio(
        result["b0_window_sum_posterior_sd"], n_injected
    )
    return result, arrays


def grid_bias(
    arrays: Sequence[Mapping[str, np.ndarray]], rate: float
) -> dict[str, Any]:
    """Grid fit of the Asimov window ``B_0 + injected`` with ``B_0`` and ``B_inj``."""
    stack = {key: np.vstack([a[key] for a in arrays]) for key in arrays[0]}
    used = stack["use_bin"].astype(bool)
    counts = stack["b0"] + stack["injected"]
    out: dict[str, Any] = {"injected_rate": float(rate)}
    for label, b_hat in (("b0", stack["b0"]), ("b_inj", stack["b_inj"])):
        median, r90 = rate_posterior_quantiles(
            counts, b_hat, stack["template"], used, (0.5, 0.9)
        )[0]
        asimov_r90 = rate_posterior_quantiles(
            b_hat, b_hat, stack["template"], used, (0.9,)
        )[0, 0]
        out[label] = {
            "rate_median": float(median),
            "rate_r90": float(r90),
            "asimov_r90_no_signal": float(asimov_r90),
        }
    out["rate_bias"] = _ratio(
        out["b_inj"]["rate_median"] - out["b0"]["rate_median"],
        out["b0"]["rate_median"],
    )
    return out


def compare(
    config: AnalysisConfig, masses: Sequence[float], groups: Sequence[str]
) -> dict[str, Any]:
    """Absorption numbers per mass, per group and in total."""
    report: dict[str, Any] = {
        "definition": (
            "absorbed_fraction = sum(B_inj - B_0) / sum(injected counts), over "
            "the used window bins; null_fraction uses B_null in place of B_inj."
        ),
        "prior_centres_note": PRIOR_CENTRE_NOTE,
        "masses": {},
    }
    for mass in masses:
        per_group: dict[str, Any] = {}
        arrays: list[dict[str, np.ndarray]] = []
        rate = float("nan")
        for group in groups:
            item = compare_group(config, group, mass)
            if item is None:
                continue
            per_group[group], window_arrays = item
            arrays.append(window_arrays)
            rate = float(
                read_yaml(absorption_fit_dir(config, group, mass) / "summary.yaml")[
                    "provenance"
                ]["absorption_test"]["injection"]["rate"]
            )
        if not per_group:
            continue
        n_injected = sum(g["injected_counts"] for g in per_group.values())
        shift = sum(g["shift_injected"] for g in per_group.values())
        total: dict[str, Any] = {
            "injected_counts": n_injected,
            "shift_injected": shift,
            "absorbed_fraction": _ratio(shift, n_injected),
            "b0_window_sum_posterior_sd": float(
                np.sqrt(
                    sum(
                        g["b0_window_sum_posterior_sd"] ** 2 for g in per_group.values()
                    )
                )
            ),
        }
        total["posterior_sd_fraction"] = _ratio(
            total["b0_window_sum_posterior_sd"], n_injected
        )
        if all("shift_null" in g for g in per_group.values()):
            null_shift = sum(g["shift_null"] for g in per_group.values())
            total["shift_null"] = null_shift
            total["null_fraction"] = _ratio(null_shift, n_injected)
            total["absorbed_fraction_vs_null"] = _ratio(shift - null_shift, n_injected)
        report["masses"][mass_label(mass)] = {
            "mass_keV": float(mass),
            "injected_rate": rate,
            "groups_present": list(per_group),
            "groups": per_group,
            "total": total,
            "grid_bias": grid_bias(arrays, rate),
        }
        logger.info(
            "%g keV: injected %d counts, f = %.3f (null %.3f, posterior sd %.3f)",
            mass,
            n_injected,
            total["absorbed_fraction"],
            total.get("null_fraction", float("nan")),
            total["posterior_sd_fraction"],
        )
    return report


def load_window(
    config: AnalysisConfig,
    mass_keV: float,
    *,
    interaction: str,
    selection: str,
    half_width_keV: float,
) -> SignalWindow:
    """Signal window at one mass over all groups, with the pipeline ``B_hat``."""
    inputs = load_signal_inputs(config, interaction=interaction, selection=selection)
    return build_signal_window(
        mass_keV,
        inputs.backgrounds,
        **inputs.window_options,
        half_width_keV=half_width_keV,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="One background refit.")
    fit.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    target = fit.add_mutually_exclusive_group(required=True)
    target.add_argument("--group", help="Detector group (with --mass or --null).")
    target.add_argument(
        "--task", type=int, help="Job-array index; needs --masses (see task_job)."
    )
    fit.add_argument("--mass", type=float, help="DM mass [keV].")
    fit.add_argument("--masses", type=float, nargs="+", help="Masses of --task.")
    rate = fit.add_mutually_exclusive_group()
    rate.add_argument("--inject", type=float, help="R_inj in counts/(kg yr).")
    rate.add_argument(
        "--inject-factor",
        type=float,
        help="R_inj = factor x median R90 from --limits.",
    )
    rate.add_argument("--null", action="store_true", help="Control fit, no signal.")
    fit.add_argument("--limits", type=Path, help="expected_limits.parquet.")
    fit.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampler seed (default: pipeline seed; +1 for the null fit).",
    )
    fit.add_argument("--interaction", default="axio-electric")
    fit.add_argument("--selection", default="all", help="Efficiency selection.")
    fit.add_argument("--half-width", type=float, default=12.5)

    cmp_ = sub.add_parser("compare", help="Compare the refits, write YAML.")
    cmp_.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    cmp_.add_argument("--masses", type=float, nargs="+", required=True)
    cmp_.add_argument(
        "--output", type=Path, default=None, help="Default: <absorption>/...yaml."
    )

    args = parser.parse_args(argv)
    if args.command == "fit":
        if args.task is not None:
            if not args.masses:
                parser.error("--task needs --masses.")
            if args.null or args.mass is not None:
                parser.error("--task sets the mass and the null fits itself.")
        elif not args.null and args.mass is None:
            parser.error("--group needs --mass (or --null).")
        if not args.null and args.inject is None and args.inject_factor is None:
            parser.error("Give --inject, --inject-factor or --null.")
        if args.inject_factor is not None and args.limits is None:
            parser.error("--inject-factor needs --limits.")
        if (args.inject or 0) < 0 or (args.inject_factor or 0) < 0:
            parser.error("The injected rate must be nonnegative.")
    return args


def run_fit(args: argparse.Namespace) -> None:
    """The ``fit`` subcommand."""
    from cmdstanpy import CmdStanModel  # noqa: PLC0415

    config = load_analysis_config(args.config)
    if args.task is not None:
        groups = list(load_background_groups(config))
        mass, group = task_job(args.task, args.masses, groups)
    else:
        mass, group = (None if args.null else args.mass), args.group

    pipeline_seed = config.background.fit.sampler.seed
    injection = None
    if mass is None:
        seed = pipeline_seed + NULL_SEED_OFFSET if args.seed is None else args.seed
        logger.info("Null fit of %s, seed %d", group, seed)
    else:
        seed = pipeline_seed if args.seed is None else args.seed
        if args.inject is not None:
            rate, source = args.inject, "--inject"
        else:
            limit = limit_at_mass(args.limits, mass)
            rate = args.inject_factor * limit
            source = f"{args.inject_factor:g} x r90_median {limit:.4g} ({args.limits})"
        window = load_window(
            config,
            mass,
            interaction=args.interaction,
            selection=args.selection,
            half_width_keV=args.half_width,
        )
        injection = group_injection(window, group, rate, source)
        logger.info(
            "%s at %g keV: R_inj = %.4g counts/(kg yr) (%s), %d counts in %d bins, "
            "seed %d",
            group,
            mass,
            rate,
            source,
            int(injection.counts.sum()),
            int(np.count_nonzero(injection.counts)),
            seed,
        )

    output_dir = absorption_fit_dir(config, group, mass)
    passed = refit_group(
        config,
        group,
        CmdStanModel(stan_file=str(STAN_FILE)),
        output_dir,
        seed=seed,
        injection=injection,
    )
    logger.info(
        "Diagnostics %s; outputs in %s", "passed" if passed else "FAILED", output_dir
    )


def run_compare(args: argparse.Namespace) -> None:
    """The ``compare`` subcommand."""
    config = load_analysis_config(args.config)
    groups = list(load_background_groups(config))
    report = compare(config, args.masses, groups)
    output = args.output or absorption_root(config) / "absorption_test.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(report, output)
    logger.info("Written %s", output)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    if args.command == "fit":
        run_fit(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    main()
