# Copyright (C) 2026 Francesco Borra
#

# ruff: noqa: T201
r"""Background model with and without the linear continuum, one group per job.

Same steps and output files as the "Fit all groups" and check cells of
``notebooks/bkg-stan-fit.ipynb``.
Counts, line mask, fit range and priors are read back from the nominal fits in
``<data_root>/background_fits``, except the prior centres of c0 and cQ. The
prefit puts many of them at zero (down to 1e-38 counts/keV), where a lognormal
prior of any width removes the linear term from the ``full`` model. Here both
are centred on 10% of the mean 2vbb level, ``0.1 * N_2nu / Q``, with ``N_2nu``
the prior centre given by the group exposure. Each group needs four fits, run in parallel:
``no_linear`` and ``full`` with a c0/cQ prior sd of 0.5, 1 and 2.

``fit`` handles one group and skips it if its comparison is already saved for
the current nominal fit; ``merge`` then writes the table of all groups, read by
``notebooks/ch4_numbers.ipynb``. On NERSC::

    sbatch scripts/run_model_comparison.sh
    PYTHONPATH=src pixi run python3 scripts/model_comparison_fits.py merge \
        --config configs/nersc.yaml

Outputs in ``<data_root>/fits/linear_test``: ``<group>/<fit>/``,
``<group>/model_comparison.yaml``, ``<group>/plots/``,
``model_comparison.parquet`` and ``bf_prior_sensitivity.png``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xarray as xr
from cmdstanpy import CmdStanModel
from dbetto import Props

from bosonic_dm.config import AnalysisConfig, load_analysis_config
from bosonic_dm.fitting.background_fit import (
    NO_LINEAR,
    STAN_FILE,
    build_stan_data,
    inits_from_prefit,
    load_background_fit,
    load_stan_data,
    run_background_fit,
    save_background_fit,
    summarize_background_fit,
)
from bosonic_dm.fitting.model_comparison import (
    check_bridge_sampling,
    compare_background_models,
    loo_compare_background_models,
)
from bosonic_dm.pipeline.background import (
    background_fit_dir,
    group_slug,
    load_background_groups,
    resolve_background_groups,
)
from bosonic_dm.plotting.model_comparison import (
    plot_bf_prior_sensitivity,
    plot_bridge_diagnostics,
    plot_linear_prior_posterior,
    plot_model_difference,
    plot_pointwise_elpd,
    plot_ppc_discrepancy,
    plot_shared_parameters,
)
from bosonic_dm.yaml_io import read_yaml, write_yaml

PRIOR_KEYS = (
    "log_rate_prior_mean",
    "log_rate_prior_sd",
    "log_shape_prior_mean",
    "log_shape_prior_sd",
)
#: c0/cQ prior sd of the nominal inputs, used by the fit called ``full``.
BASE_SD = 1.0
PRIOR_SDS = (0.5, BASE_SD, 2.0)
#: Prior centre of c0 and cQ, as a fraction of the mean 2vbb counts/keV.
LINEAR_FRACTION = 0.1
SEED = 12345
SIGNAL_WINDOW_KEV = 5.0
RECORD_NAME = "model_comparison.yaml"


def comparison_dir(config: AnalysisConfig) -> Path:
    """Return the root of the comparison fits, apart from the nominal ones."""
    return config.paths.data_root / "fits" / "linear_test"


def fit_name(sd: float) -> str:
    """Return the directory of the full-model fit with a c0/cQ prior sd."""
    return "full" if sd == BASE_SD else f"full_c0cQ_sd{sd:g}"


def linear_prior_centre(nominal: Mapping[str, Any]) -> float:
    """Prior centre of c0 and cQ [counts/keV]: a fraction of the 2vbb level."""
    n_2nu = float(np.exp(nominal["log_rate_prior_mean"][0]))
    return LINEAR_FRACTION * n_2nu / float(nominal["Q"])


def build_variants(nominal: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Stan data of the four fits, from the data of the nominal fit."""
    spectrum = {
        "bin_edges": nominal["edges"],
        "counts_analysis": nominal["counts"],
        "fit_mask": nominal["use_bin"],
    }
    priors = {key: np.asarray(nominal[key], dtype=float) for key in PRIOR_KEYS}
    if not np.allclose(priors["log_rate_prior_sd"][2:], BASE_SD):
        msg = f"The c0/cQ prior sd of the nominal fit is not {BASE_SD:g}."
        raise ValueError(msg)
    variants = {"no_linear": build_stan_data(spectrum, priors, fixed=NO_LINEAR)}
    for key, value in nominal.items():
        if not np.array_equal(variants["no_linear"][key], value):
            msg = f"{key} differs from the nominal fit (is its model no_linear?)."
            raise ValueError(msg)
    centre = np.log(linear_prior_centre(nominal))
    rate_mean = np.r_[priors["log_rate_prior_mean"][:2], centre, centre]
    for sd in PRIOR_SDS:
        rate_sd = np.r_[priors["log_rate_prior_sd"][:2], sd, sd]
        variants[fit_name(sd)] = build_stan_data(
            spectrum,
            {**priors, "log_rate_prior_mean": rate_mean, "log_rate_prior_sd": rate_sd},
        )
    return variants


def is_current(group_dir: Path, variants: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether every saved fit of a finished comparison has these inputs."""
    if not (group_dir / RECORD_NAME).is_file():
        return False
    for name, data in variants.items():
        if not (group_dir / name / "summary.yaml").is_file():
            return False
        saved = load_stan_data(group_dir / name)
        if not all(np.array_equal(saved[key], data[key]) for key in data):
            return False
    return True


def fit_group(config: AnalysisConfig, group: str, draws: int) -> None:
    """Run the four fits of a group in parallel and save their comparison."""
    nominal_dir = background_fit_dir(config, group)
    group_dir = comparison_dir(config) / group_slug(group)
    nominal = load_stan_data(nominal_dir)
    variants = build_variants(nominal)
    centre = linear_prior_centre(nominal)
    # A record left by older inputs must not survive an interrupted job.
    (group_dir / RECORD_NAME).unlink(missing_ok=True)
    fit_config = config.background.fit
    prefit = Props.read_from(str(fit_config.prefit_dictionary))[group][
        fit_config.prefit_key
    ]
    prefit = {**prefit, "linear_parameters": [centre, centre]}  # starting points
    model = CmdStanModel(stan_file=str(STAN_FILE))

    def sample(name: str) -> Any:
        fixed = NO_LINEAR if name == "no_linear" else None
        return run_background_fit(
            model,
            variants[name],
            seed=SEED,
            iter_sampling=draws,
            inits=inits_from_prefit(prefit, fixed=fixed),
        )

    with ThreadPoolExecutor(max_workers=len(variants)) as pool:
        fits = dict(zip(variants, pool.map(sample, variants), strict=True))
    print(f"{group}: sampling done", flush=True)

    passed = {}
    for name, fit in fits.items():
        summary = summarize_background_fit(fit, variants[name])
        provenance = {"group": group, "inputs": str(nominal_dir), "model": name}
        save_background_fit(
            fit, summary, variants[name], group_dir / name, provenance=provenance
        )
        passed[name] = bool(summary.passed)
        print(f"{group} / {name}: passed={summary.passed}", summary.diagnostics)
        for key in ("c0", "cQ"):
            if key in summary.parameters:
                p = summary.parameters[key]
                print(
                    f"    {key} [counts/keV]: prior centre {centre:.3g}, posterior "
                    f"{p['median']:.3g} [{p['eti95_lb']:.3g}, {p['eti95_ub']:.3g}]"
                )

    reference = (fits["no_linear"], variants["no_linear"])
    loo = loo_compare_background_models(fits["full"], variants["full"], *reference)
    factors = {
        sd: compare_background_models(
            fits[fit_name(sd)], variants[fit_name(sd)], *reference
        )
        for sd in PRIOR_SDS
    }
    for sd, factor in factors.items():
        print(
            f"{group}  sd={sd:g}: ln BF = {factor.log_bf:.2f} ± {factor.log_bf_sd:.2f}"
        )
    write_yaml(
        {
            "group": group,
            "passed_diagnostics": passed,
            "linear_prior_centre_counts_per_keV": centre,
            "bayes_factor": factors[BASE_SD].as_dict(),
            "loo": loo.rename_axis("model").reset_index().to_dict("records"),
            "prior_sensitivity": [
                {"c0_cQ_prior_sd": sd, **factor.as_dict()}
                for sd, factor in factors.items()
            ],
            "bf_draws_per_chain": draws,
            "fits": {name: f"{name}/" for name in variants},
        },
        group_dir / RECORD_NAME,
    )


def plot_group(config: AnalysisConfig, group: str) -> None:
    """Draw the comparison plots of a group from its saved fits."""
    group_dir = comparison_dir(config) / group_slug(group)
    out = group_dir / "plots"
    full, reduced = "full", "no_linear"
    data = {name: load_stan_data(group_dir / name) for name in (full, reduced)}
    names = {reduced, *(fit_name(sd) for sd in PRIOR_SDS)}
    post = {n: xr.open_datatree(group_dir / n / "posterior.nc") for n in names}
    try:
        plot_model_difference(
            load_background_fit(group_dir / full),
            load_background_fit(group_dir / reduced),
            data[full]["counts"],
            window_keV=SIGNAL_WINDOW_KEV,
            title=group,
            output_path=out / "model_difference.png",
        )
        pair = (post[full], post[reduced])
        plot_pointwise_elpd(
            *pair, data[full], title=group, output_path=out / "pointwise_elpd.png"
        )
        plot_linear_prior_posterior(
            post[full],
            data[full],
            prior_sds=PRIOR_SDS,
            sensitivity_posteriors={sd: post[fit_name(sd)] for sd in PRIOR_SDS},
            title=group,
            output_path=out / "linear_prior_posterior.png",
        )
        plot_shared_parameters(
            *pair, title=group, output_path=out / "shared_parameters.png"
        )
        plot_ppc_discrepancy(
            *pair, data[full], title=group, output_path=out / "ppc_discrepancy.png"
        )
        for name in (full, reduced):
            check = check_bridge_sampling(post[name], data[name])
            spread = np.std([r.log_ml for r in check.by_seed], ddof=1)
            print(
                f"{group} / {name}: ln Z = {check.result.log_ml:.3f} ± "
                f"{check.result.log_ml_sd:.3f}, seed spread {spread:.3f}"
            )
            plot_bridge_diagnostics(
                check, title=f"{group} / {name}", output_path=out / f"bridge_{name}.png"
            )
    finally:
        plt.close("all")
        for tree in post.values():
            tree.close()


def table_rows(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows of ``model_comparison.parquet`` from the record of one group."""
    loo = {row["model"]: row for row in record["loo"]}
    # Positive favours the full model. The dse of the best model is 0, so the
    # largest one is the standard error of the difference.
    difference = float(loo["full"]["elpd"]) - float(loo["no linear"]["elpd"])
    error = max(float(row["dse"]) for row in record["loo"])
    return [
        {
            "group": record["group"],
            "c0_cQ_prior_sd": float(entry["c0_cQ_prior_sd"]),
            "log_bf": float(entry["log_bf"]),
            "log_bf_sd": float(entry["log_bf_sd"]),
            "elpd_full_minus_no_linear": difference,
            "elpd_diff_se": error,
        }
        for entry in record["prior_sensitivity"]
    ]


def merge(config: AnalysisConfig, groups: Sequence[str]) -> pl.DataFrame:
    """Write the table and prior-sensitivity plot of all finished groups."""
    root = comparison_dir(config)
    records, missing = {}, []
    for group in groups:
        group_dir = root / group_slug(group)
        variants = build_variants(load_stan_data(background_fit_dir(config, group)))
        if is_current(group_dir, variants):
            records[group] = read_yaml(group_dir / RECORD_NAME)
        else:
            missing.append(group)
    if missing:
        msg = f"No comparison for the current nominal fit of: {missing}"
        raise SystemExit(msg)
    table = pl.DataFrame([row for r in records.values() for row in table_rows(r)])
    table.write_parquet(root / "model_comparison.parquet")
    plot_bf_prior_sensitivity(records, output_path=root / "bf_prior_sensitivity.png")
    plt.close("all")
    for group, record in records.items():
        failed = [
            name
            for name in record["fits"]
            if not load_background_fit(root / group_slug(group) / name).passed
        ]
        if failed:
            print(f"WARNING {group}: failed the sampler diagnostics: {failed}")
    return table


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``fit`` for one group or ``merge`` for all of them."""
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Fit and compare one group.")
    target = fit.add_mutually_exclusive_group(required=True)
    target.add_argument("--group", help="Detector group.")
    target.add_argument("--task", type=int, help="Index in groups_dict.yaml.")
    fit.add_argument("--draws", type=int, default=4000, help="Draws per chain.")
    fit.add_argument("--overwrite", action="store_true", help="Refit a done group.")
    merge_parser = commands.add_parser("merge", help="Collect every group.")
    merge_parser.add_argument("--groups", nargs="+", help="Default: all.")
    for sub in (fit, merge_parser):
        sub.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    args = parser.parse_args(argv)

    config = load_analysis_config(args.config)
    available = list(load_background_groups(config))
    if args.command == "merge":
        table = merge(config, resolve_background_groups(args.groups, available))
        with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=2):
            print(table)
        return
    if args.task is not None and not 0 <= args.task < len(available):
        parser.error(f"--task must be between 0 and {len(available) - 1}.")
    name = available[args.task] if args.task is not None else args.group
    (group,) = resolve_background_groups([name], available)
    peaks = ", ".join(f"{peak:.1f}" for peak in config.background.fit.peaks_keV)
    nominal_dir = background_fit_dir(config, group)
    print(f"{group}: inputs {nominal_dir}; lines in the config [keV]: {peaks}")
    variants = build_variants(load_stan_data(nominal_dir))
    masked = read_yaml(nominal_dir / "summary.yaml")["excluded_intervals_keV"]
    print(f"{group}: intervals masked in the nominal fit [keV]: {masked}", flush=True)
    if not args.overwrite and is_current(
        comparison_dir(config) / group_slug(group), variants
    ):
        print(f"{group}: already done, only the plots are drawn")
    else:
        fit_group(config, group, args.draws)
    plot_group(config, group)


if __name__ == "__main__":
    main()
