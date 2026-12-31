# Copyright (C) 2026 Francesco Borra
#

# ruff: noqa: T201
r"""Check the saved background fits of every detector group (read only, no refit).

Reads the products of ``bosonic-dm background --stage fit fit-plots`` and prints,
per group: whether the fit used the current detector grouping (exposure) and the
settings of the config, the sampler diagnostics, the goodness of fit, the bins
with a large LOO residual, the significance of the gamma lines and the posterior
of the parameters against their priors. The goodness of fit is recomputed from
``posterior.nc``, so it cannot come from the plots of an older fit.

Each check is ``ok``, ``WARN`` (look at the plots) or ``FAIL`` (do not use the
fit). The exit status is 1 if any check fails.

Example, from the repository root on NERSC::

    PYTHONPATH=src pixi run python3 scripts/check_background_fits.py \
        --config configs/nersc.yaml --data-root data/v7 --compare-root data/v5
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from dbetto import Props
from scipy.stats import norm, poisson

from bosonic_dm.config import (
    DEFAULT_BACKGROUND_FIT_PEAKS_KEV,
    AnalysisConfig,
    load_analysis_config,
)
from bosonic_dm.cuts import compute_group_exposure
from bosonic_dm.fitting.background_fit import (
    BACKGROUND_PARAMETERS,
    BackgroundFitSummary,
    load_background_fit,
    load_stan_data,
)
from bosonic_dm.pipeline.background import (
    background_fit_dir,
    background_fit_plot_paths,
    load_background_groups,
    open_background_posterior,
    resolve_background_groups,
)
from bosonic_dm.pipeline.manifest import current_background_fit_setup
from bosonic_dm.plotting.background_fit import (
    background_loo_pit,
    background_predictive_checks,
    excluded_window_excess,
)
from bosonic_dm.yaml_io import read_yaml, write_yaml

OK, WARN, FAIL = "ok", "WARN", "FAIL"
_SEVERITY = {OK: 0, WARN: 1, FAIL: 2}

#: Ac-228 lines seen in ICPC group2 on 2026-12-11, not in the standard table.
EXTRA_LINES_KEV = (338.32, 463.0, 835.7)
EXPOSURE_TOLERANCE = 1e-3
P_VALUE_MIN = 0.05
PARETO_K_MAX = 0.7
Z_FLAG = 3.0
#: Flagged bins closer than this [keV] count as one local structure.
CLUSTER_KEV = 5.0
LINE_SIGMA = 3.0
#: Distance of the posterior median from the prior centre, in prior sd.
PRIOR_PULL_MAX = 2.0
#: Energy regions [keV] of the comparison with an older set of fits.
COMPARE_REGIONS_KEV = ((110.0, 200.0), (200.0, 565.0), (565.0, 1100.0))


def with_data_root(config: AnalysisConfig, data_root: Path) -> AnalysisConfig:
    """Return ``config`` with every product path moved under ``data_root``."""
    root = data_root.resolve()
    return replace(
        config,
        paths=replace(
            config.paths,
            data_root=root,
            parquet_root=root / "parquet",
            dictionaries_root=root / "dictionaries",
            plots_root=root / "plots",
        ),
    )


def line_significances(
    summary: BackgroundFitSummary, lines_keV: Sequence[float], half_width_keV: float
) -> list[dict[str, Any]]:
    """Significance of the counts in a window around each gamma line.

    Each window is evaluated alone, so close lines are not merged into one
    window. Lines whose window leaves the fit range are skipped. The model of a
    line that is not ``masked`` was fitted on it too, which lowers its excess.
    """
    edges = summary.bin_edges
    centres = 0.5 * (edges[:-1] + edges[1:])
    rows = []
    for line in sorted(set(lines_keV)):
        if line - half_width_keV < edges[0] or line + half_width_keV > edges[-1]:
            continue
        window = np.abs(centres - line) <= half_width_keV
        if not window.any():
            continue
        excess = excluded_window_excess(
            replace(summary, used_in_fit=~window), summary.counts
        ).row(0, named=True)
        rows.append(
            {
                "line_keV": float(line),
                "masked": bool(not summary.used_in_fit[window].any()),
                "excess": float(excess["excess"]),
                "significance": float(excess["significance"]),
            }
        )
    return rows


def prior_posterior(
    summary: BackgroundFitSummary, stan_data: Mapping[str, Any]
) -> dict[str, dict[str, float]]:
    """Prior centre, posterior and their distance in prior sd, per parameter."""
    means = np.concatenate(
        [stan_data["log_rate_prior_mean"], stan_data["log_shape_prior_mean"]]
    )
    sds = np.concatenate(
        [stan_data["log_rate_prior_sd"], stan_data["log_shape_prior_sd"]]
    )
    table = {}
    for name, mean, sd in zip(BACKGROUND_PARAMETERS, means, sds, strict=True):
        if name not in summary.parameters:
            continue
        post = summary.parameters[name]
        table[name] = {
            "prior_centre": float(np.exp(mean)),
            "median": float(post["median"]),
            "eti95_lb": float(post["eti95_lb"]),
            "eti95_ub": float(post["eti95_ub"]),
            "pull_prior_sd": float((np.log(post["median"]) - mean) / sd),
        }
    return table


def _setup_differences(
    fitted: Mapping[str, Any], current: Mapping[str, Any]
) -> list[str]:
    """Names of the fit settings that differ, ignoring the prefit file path."""
    names = (set(fitted) | set(current)) - {"prefit_dictionary"}
    return sorted(name for name in names if fitted.get(name) != current.get(name))


def _has_cluster(energies: np.ndarray) -> bool:
    """Whether two flagged bins lie within ``CLUSTER_KEV`` of each other."""
    return bool(np.any(np.diff(np.sort(energies)) <= CLUSTER_KEV))


def check_group(
    config: AnalysisConfig,
    group: str,
    group_dict: Mapping[str, Any],
    eres_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Run every check on one group; ``status`` maps each check to its verdict."""
    fit_dir = background_fit_dir(config, group)
    if not (fit_dir / "summary.yaml").is_file():
        return {"fit_dir": str(fit_dir), "status": {"files": FAIL}}

    record = read_yaml(fit_dir / "summary.yaml")
    summary = load_background_fit(fit_dir)
    stan_data = load_stan_data(fit_dir)
    provenance = record.get("provenance") or {}
    status: dict[str, str] = {}

    missing = [
        path.name
        for path in background_fit_plot_paths(config, group).values()
        if not path.exists()
    ]
    status["files"] = WARN if missing else OK

    expected = compute_group_exposure(eres_dict, group_dict)
    fitted = provenance.get("exposure_kg_yr")
    if fitted is None:
        status["grouping"] = WARN
    else:
        agrees = abs(fitted / expected - 1) < EXPOSURE_TOLERANCE
        status["grouping"] = OK if agrees else FAIL

    differences = _setup_differences(
        provenance.get("fit_setup") or {}, current_background_fit_setup(config)
    )
    status["settings"] = WARN if differences else OK
    status["sampler"] = OK if summary.passed else FAIL

    posterior = open_background_posterior(fit_dir)
    try:
        deviance = background_predictive_checks(posterior, stan_data)["deviance"]
        loo = background_loo_pit(posterior, stan_data)
    finally:
        posterior.close()
    status["deviance"] = OK if deviance.p_value >= P_VALUE_MIN else WARN
    status["loo_pit"] = OK if loo.p_value >= P_VALUE_MIN else WARN
    max_k = float(np.max(loo.pareto_k))
    status["pareto_k"] = OK if max_k < PARETO_K_MAX else WARN

    z = norm.ppf(np.clip(loo.pit, 1e-12, 1 - 1e-12))
    flagged = np.abs(z) > Z_FLAG
    n_expected = float(2 * norm.sf(Z_FLAG) * z.size)
    too_many = poisson.sf(flagged.sum() - 1, n_expected) < 0.01
    local = too_many or _has_cluster(loo.energy[flagged])
    status["local"] = WARN if local else OK

    half_width = float(
        provenance.get(
            "exclusion_width_keV", config.background.fit.peak_exclusion_width_keV
        )
    )
    masked_lines = provenance.get("peaks_keV") or ()
    lines = line_significances(
        summary,
        [*DEFAULT_BACKGROUND_FIT_PEAKS_KEV, *EXTRA_LINES_KEV, *masked_lines],
        half_width,
    )
    unmasked = [r for r in lines if not r["masked"] and r["significance"] > LINE_SIGMA]
    status["lines"] = WARN if unmasked else OK

    parameters = prior_posterior(summary, stan_data)
    far = [n for n, p in parameters.items() if abs(p["pull_prior_sd"]) > PRIOR_PULL_MAX]
    status["priors"] = WARN if far else OK

    return {
        "fit_dir": str(fit_dir),
        "status": status,
        "missing_plots": missing,
        "exposure_kg_yr": {
            "fitted": None if fitted is None else float(fitted),
            "current_groups": float(expected),
        },
        "settings_differ": differences,
        "masked_lines_keV": [float(value) for value in masked_lines],
        "diagnostics": dict(summary.diagnostics),
        "goodness_of_fit": {
            "deviance_bayesian_p_value": float(deviance.p_value),
            "loo_pit_uniformity_p_value": float(loo.p_value),
            "max_pareto_k": max_k,
            "n_abs_z_above_3": int(flagged.sum()),
            "expected_abs_z_above_3": n_expected,
            "flagged_bins": [
                {"energy_keV": float(e), "z": float(value)}
                for e, value in zip(loo.energy[flagged], z[flagged], strict=True)
            ],
        },
        "lines": lines,
        "parameters": parameters,
        "far_from_prior": far,
    }


def compare_fits(new_dir: Path, old_dir: Path) -> dict[str, float] | None:
    """Median ratio new/old of ``B_hat`` per exposure, by energy region.

    ``None`` if the old fit, or the exposure of either fit, is missing.
    """
    if not (old_dir / "summary.yaml").is_file():
        return None
    tables, exposures = [], []
    for fit_dir in (new_dir, old_dir):
        provenance = read_yaml(fit_dir / "summary.yaml").get("provenance") or {}
        if provenance.get("exposure_kg_yr") is None:
            return None
        exposures.append(float(provenance["exposure_kg_yr"]))
        tables.append(
            pl.read_parquet(fit_dir / "bhat.parquet").select(
                "bin_lo_keV", "bin_hi_keV", "B_hat"
            )
        )
    both = tables[0].join(tables[1], on=["bin_lo_keV", "bin_hi_keV"], suffix="_old")
    ratio = (both["B_hat"] / exposures[0]) / (both["B_hat_old"] / exposures[1])
    low = both["bin_lo_keV"]
    result = {"exposure": exposures[0] / exposures[1]}
    for lo, hi in COMPARE_REGIONS_KEV:
        values = ratio.filter((low >= lo) & (low < hi))
        if len(values):
            result[f"{lo:.0f}-{hi:.0f} keV"] = float(values.median())
    return result


def overall_status(record: Mapping[str, Any]) -> str:
    """Return the worst verdict of a ``check_group`` record."""
    return max(record["status"].values(), key=_SEVERITY.__getitem__)


def format_group(group: str, record: Mapping[str, Any]) -> str:
    """Text report of one group."""
    status = record["status"]
    lines = [f"\n=== {group}: {overall_status(record)} ==="]

    def row(name: str, text: str) -> None:
        lines.append(f"  [{status[name]:>4}] {name:9} {text}")

    if "sampler" not in status:
        row("files", f"no fit in {record['fit_dir']}")
        return "\n".join(lines)

    missing = record["missing_plots"]
    row("files", f"missing plots: {missing}" if missing else "fit and plots found")
    exposure = record["exposure_kg_yr"]
    fitted = exposure["fitted"]
    row(
        "grouping",
        f"exposure in the fit {'not saved' if fitted is None else f'{fitted:.2f}'}, "
        f"from the current groups {exposure['current_groups']:.2f} kg yr",
    )
    differ = record["settings_differ"]
    masked = ", ".join(f"{value:.1f}" for value in record["masked_lines_keV"])
    row(
        "settings",
        (f"differ from the config: {differ}; " if differ else "as in the config; ")
        + f"masked lines [keV]: {masked or 'none'}",
    )
    diag = record["diagnostics"]
    row(
        "sampler",
        f"divergences {diag['divergences']}, treedepth hits "
        f"{diag['max_treedepth_hits']}, R-hat {diag['r_hat_max']:.4f}, ESS bulk/tail "
        f"{diag['ess_bulk_min']:.0f}/{diag['ess_tail_min']:.0f}, "
        f"E-BFMI {diag['e_bfmi_min']:.2f}",
    )
    gof = record["goodness_of_fit"]
    row("deviance", f"Bayesian p = {gof['deviance_bayesian_p_value']:.3f}")
    row("loo_pit", f"uniformity-test p = {gof['loo_pit_uniformity_p_value']:.3g}")
    row("pareto_k", f"max k-hat = {gof['max_pareto_k']:.2f}")
    bins = ", ".join(
        f"{b['energy_keV']:.1f} ({b['z']:+.1f})" for b in gof["flagged_bins"]
    )
    row(
        "local",
        f"|z|>3 in {gof['n_abs_z_above_3']} bins "
        f"({gof['expected_abs_z_above_3']:.1f} expected): {bins or '-'}",
    )
    for masked_flag, label in ((True, "masked"), (False, "not masked")):
        text = "  ".join(
            f"{r['line_keV']:.1f}: {r['significance']:+.1f}"
            for r in record["lines"]
            if r["masked"] == masked_flag
        )
        text = f"{label} [sigma]  {text or '-'}"
        if masked_flag:
            row("lines", text)
        else:
            lines.append(f"  {'':16} {text}")
    far = record["far_from_prior"]
    row("priors", f"far from the prior: {far}" if far else "posteriors near the priors")
    for name, p in record["parameters"].items():
        lines.append(
            f"  {'':16} {name:10} prior {p['prior_centre']:.4g}, posterior "
            f"{p['median']:.4g} [{p['eti95_lb']:.4g}, {p['eti95_ub']:.4g}], "
            f"{p['pull_prior_sd']:+.1f} prior sd"
        )
    if record.get("compare"):
        text = "  ".join(f"{k}: {v:.3f}" for k, v in record["compare"].items())
        lines.append(f"  {'':16} new/old, B_hat per exposure (and exposure): {text}")
    return "\n".join(lines)


def format_overview(records: Mapping[str, Mapping[str, Any]]) -> str:
    """One line per group, with the numbers of the thesis table."""
    lines = [
        f"\n{'group':12} {'X[kg yr]':>8} {'p_dev':>6} {'p_LOO':>8} "
        f"{'|z|>3':>5} {'k_max':>5}  verdict"
    ]
    total = 0.0
    for group, record in records.items():
        verdict = overall_status(record)
        bad = [name for name, value in record["status"].items() if value != OK]
        note = f"{verdict} {', '.join(bad)}".strip()
        if "sampler" not in record["status"]:
            lines.append(
                f"{group:12} {'-':>8} {'-':>6} {'-':>8} {'-':>5} {'-':>5}  {note}"
            )
            continue
        fitted = record["exposure_kg_yr"]["fitted"]
        total += fitted or 0.0
        gof = record["goodness_of_fit"]
        lines.append(
            f"{group:12} {'?' if fitted is None else f'{fitted:.2f}':>8} "
            f"{gof['deviance_bayesian_p_value']:6.3f} "
            f"{gof['loo_pit_uniformity_p_value']:8.3g} "
            f"{gof['n_abs_z_above_3']:5d} {gof['max_pareto_k']:5.2f}  {note}"
        )
    lines.append(f"{'total':12} {total:8.2f}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    parser.add_argument(
        "--data-root", type=Path, help="Products to check (default: config data_root)."
    )
    parser.add_argument(
        "--compare-root", type=Path, help="Older products to compare B_hat with."
    )
    parser.add_argument("--groups", nargs="+", help="Groups to check (default: all).")
    parser.add_argument("--output", type=Path, help="Also write the results as YAML.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report; return 1 if any check fails."""
    logging.basicConfig(level=logging.WARNING)
    args = parse_args(argv)
    config = load_analysis_config(args.config)
    if args.data_root is not None:
        config = with_data_root(config, args.data_root)
    groups_dict = load_background_groups(config)
    eres_dict = Props.read_from(
        str(config.paths.inputs_root / "dictionaries" / "eres_dict.yaml")
    )

    print(f"fits: {config.paths.data_root}\ngroups: {config.detector_groups}")
    records = {}
    for group in resolve_background_groups(args.groups, groups_dict):
        record = check_group(config, group, groups_dict[group], eres_dict)
        if args.compare_root is not None and "sampler" in record["status"]:
            old = with_data_root(config, args.compare_root)
            record["compare"] = compare_fits(
                background_fit_dir(config, group), background_fit_dir(old, group)
            )
        records[group] = record
        print(format_group(group, record), flush=True)
    print(format_overview(records))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(records, args.output)
        print(f"\nwritten: {args.output}")
    return int(any(overall_status(record) == FAIL for record in records.values()))


if __name__ == "__main__":
    sys.exit(main())
