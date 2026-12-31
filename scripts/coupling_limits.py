# Copyright (C) 2026 Francesco Borra
#

r"""Expected coupling limits (g_ae or kappa) from the expected rate limits.

Reads ``expected_limits.parquet`` and ``expected_limits.yaml`` written by
``scripts/expected_sensitivity.py`` and the rate table of the model
(``<inputs>/theory/<model>_rates.csv``), and converts every rate quantile with
``g = sqrt(R90 / (365.25 * R_abs(m)))``. No fit is rerun.

If the limits came from ``--signal-model``, the model and rate table recorded
there are used, so the conversion matches the ``xi`` of the fit. Otherwise the
limit is absorption only and ``--model`` picks the conversion. Limits from
``--signal-model`` are refused if ``rate_compton`` is zero in their rate table:
they are absorption only (``xi = 0``) and must be computed again.

``--cut-acceptance configs/signal_systematics.yaml`` divides the rate limits by
the acceptance of the quality cuts and of the LAr veto for accidental light,
which the simulated efficiencies of the fit do not contain:
``g = sqrt(R90 / (acceptance(m) * 365.25 * R_abs(m)))``. It is applied here and
nowhere else; the ``r90_*`` columns stay those of the fit. Without the option
the couplings are not corrected, and the script says so.

``--write-rate-table`` first builds the rate table from the Ge photoelectric
cross section (``--sigma-pe``, default ``<inputs>/theory/ge_sigma_pe_xcom.csv``)
with ``bosonic_dm.physics.rates``.

Example::

    PYTHONPATH=src pixi run python3 scripts/coupling_limits.py \
        --limits-dir data/v5/sensitivity/smoke --model alp --write-rate-table

The standard limits are the Stan ones, written by
``scripts/stan_grid_comparison.py --compare-only``; ``--limits-dir`` accepts
that directory too. The plot then shows the Stan median and bands, broken at
the masked gamma lines, and the median of ``--grid-limits-dir``::

    PYTHONPATH=src pixi run python3 scripts/coupling_limits.py \
        --limits-dir data/v7/sensitivity/stan_alp \
        --grid-limits-dir data/v7/sensitivity/alp

Outputs in ``--outdir`` (default ``--limits-dir``):
``coupling_limits_<model>.parquet``, ``coupling_limits_<model>.yaml`` and
``coupling_limits_<model>.png``.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from bosonic_dm.config import load_analysis_config
from bosonic_dm.fitting.signal_models import (
    SIGNAL_MODELS,
    coupling_summary,
    load_rate_table,
    rate_table_path,
    require_compton_rate,
)
from bosonic_dm.fitting.stan_utils import sha256_file
from bosonic_dm.fitting.systematics import (
    CutAcceptance,
    load_cut_acceptance,
    load_signal_systematics,
)
from bosonic_dm.physics.rates import (
    A_GE_ENRICHED,
    RHO_DM_GEV_CM3,
    build_rate_table,
    load_sigma_pe,
    write_rate_table,
)
from bosonic_dm.plotting.sensitivity import (
    plot_expected_coupling,
    plot_stan_coupling,
)
from bosonic_dm.yaml_io import read_yaml, write_yaml

logger = logging.getLogger("coupling_limits")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--limits-dir",
        type=Path,
        required=True,
        help="Output directory of expected_sensitivity.py or of "
        "stan_grid_comparison.py --compare-only.",
    )
    parser.add_argument(
        "--grid-limits-dir",
        type=Path,
        default=None,
        help="Grid limits drawn for comparison with Stan limits.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(SIGNAL_MODELS),
        default=None,
        help="Model of the conversion; default: the --signal-model of the limits.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Analysis YAML; default: the one recorded with the limits.",
    )
    parser.add_argument(
        "--cut-acceptance",
        type=Path,
        default=None,
        metavar="FILE",
        help="Correct for the cut acceptances of this file "
        "(configs/signal_systematics.yaml).",
    )
    parser.add_argument("--rate-table", type=Path, default=None)
    parser.add_argument(
        "--write-rate-table",
        action="store_true",
        help="Build the rate table from --sigma-pe (overwrites it).",
    )
    parser.add_argument("--sigma-pe", type=Path, default=None)
    parser.add_argument("--rho-dm", type=float, default=RHO_DM_GEV_CM3)
    parser.add_argument("--mass-number", type=float, default=A_GE_ENRICHED)
    parser.add_argument("--outdir", type=Path, default=None)
    return parser.parse_args(argv)


def resolve_model(args: argparse.Namespace, recorded: str | None) -> str:
    """Model of the conversion: the recorded one, or ``--model``.

    Raises
    ------
    SystemExit
        If neither is given, or they differ.
    """
    if recorded is not None and args.model not in (None, recorded):
        msg = (
            f"The limits were computed with --signal-model {recorded}; "
            f"--model {args.model} would not match their efficiency."
        )
        raise SystemExit(msg)
    model = recorded or args.model
    if model is None:
        msg = "The limits are absorption only: choose the model with --model."
        raise SystemExit(msg)
    return model


def table_header(path: Path) -> list[str]:
    """The ``#`` comment lines at the top of a CSV, without the ``#``."""
    lines = []
    with path.open() as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            lines.append(line[1:].strip())
    return lines


def limits_method(summary: pl.DataFrame, record: Mapping[str, Any]) -> str:
    """``"stan"`` or ``"grid"``; tables without a method are grid ones.

    Raises
    ------
    SystemExit
        If the table and its YAML record name different methods.
    """
    in_table = (
        summary["method"].unique().to_list()
        if "method" in summary.columns
        else ["grid"]
    )
    recorded = record.get("method", "grid")
    if in_table != [recorded]:
        msg = f"expected_limits.parquet says {in_table}, its YAML says {recorded!r}."
        raise SystemExit(msg)
    return recorded


def load_grid_limits(directory: Path, record: Mapping[str, Any]) -> pl.DataFrame:
    """Grid limits to compare with the Stan ones of ``record``.

    Raises
    ------
    SystemExit
        If ``directory`` holds no grid limits, or they come from other
        settings, another signal model or another background.
    """
    other = read_yaml(directory / "expected_limits.yaml")
    table = pl.read_parquet(directory / "expected_limits.parquet")
    if limits_method(table, other) != "grid":
        msg = f"{directory} does not contain grid limits."
        raise SystemExit(msg)

    def settings(source: Mapping[str, Any]) -> dict[str, object]:
        keys = ("credibility", "n_toys", "base_seed", "half_width_keV", "exposure_key")
        return {
            **{key: source.get(key) for key in keys},
            "signal_model": source.get("inputs", {}).get("signal_model"),
            "systematics": source.get("systematics"),
            "background files": {
                name: group.get("files_sha256")
                for name, group in (source.get("groups") or {}).items()
            },
        }

    ours, theirs = settings(record), settings(other)
    different = [key for key in ours if ours[key] != theirs[key]]
    if different:
        msg = f"The grid limits in {directory} differ from the Stan ones: {different}."
        raise SystemExit(msg)
    return table


def cut_acceptance_for(path: Path, record: Mapping[str, Any]) -> CutAcceptance:
    """Cut acceptances of ``path``, checked against the limits of ``record``.

    Raises
    ------
    SystemExit
        If an acceptance is missing, the limits already contain one, or they
        were marginalised with other uncertainties than those of ``path``.
    """
    if record.get("cut_acceptance") is not None:
        msg = "The rate limits already contain the cut acceptance."
        raise SystemExit(msg)
    try:
        acceptance = load_cut_acceptance(path)
        uncertainties = load_signal_systematics(path).record()
    except ValueError as err:
        raise SystemExit(str(err)) from err
    if record.get("systematics") not in (None, uncertainties):
        msg = f"The limits were marginalised with other uncertainties than {path}."
        raise SystemExit(msg)
    return acceptance


def main(argv: Sequence[str] | None = None) -> None:
    """Convert the expected rate limits to coupling limits and plot them."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    record = read_yaml(args.limits_dir / "expected_limits.yaml")
    inputs = record.get("inputs", {})
    recorded_model = inputs.get("signal_model")
    model = resolve_model(args, recorded_model)
    if args.write_rate_table and recorded_model is not None:
        msg = (
            "--write-rate-table would replace the rate table whose xi the "
            "fit used; build it before running expected_sensitivity.py."
        )
        raise SystemExit(msg)
    summary = pl.read_parquet(args.limits_dir / "expected_limits.parquet")
    method = limits_method(summary, record)
    acceptance = None
    if args.cut_acceptance is not None:
        acceptance = cut_acceptance_for(args.cut_acceptance, record)
    else:
        logger.warning(
            "No --cut-acceptance: the couplings are not corrected for the quality "
            "cuts and the LAr veto."
        )
    grid = None
    if args.grid_limits_dir is not None:
        if method != "stan":
            msg = "--grid-limits-dir needs Stan limits in --limits-dir."
            raise SystemExit(msg)
        grid = load_grid_limits(args.grid_limits_dir, record)

    config_path = args.config or (
        Path(inputs["config"]) if inputs.get("config") else None
    )
    config = load_analysis_config(config_path) if config_path is not None else None

    def default_path(name: str) -> Path:
        if config is None:
            msg = f"Give --{name} or --config: no config is recorded with the limits."
            raise SystemExit(msg)
        if name == "rate-table":
            return rate_table_path(config, model)
        return config.paths.inputs_root / "theory" / "ge_sigma_pe_xcom.csv"

    recorded_table = inputs.get("rate_table")
    rate_path = args.rate_table or (
        Path(recorded_table) if recorded_table else default_path("rate-table")
    )
    if recorded_table and Path(recorded_table) != rate_path:
        logger.warning(
            "Converting with %s, but the fit used %s for xi.", rate_path, recorded_table
        )

    if recorded_model is not None:
        # The recorded table gave the xi of the fit; rate_path only converts.
        fit_table = Path(recorded_table) if recorded_table else None
        try:
            require_compton_rate(rate_path)
            if fit_table is not None and fit_table.is_file():
                require_compton_rate(fit_table)
        except ValueError as err:
            raise SystemExit(str(err)) from err
        fit_hash = record.get("fit_settings", {}).get("sha256", {}).get("rate_table")
        if (
            fit_hash is not None
            and rate_path == fit_table
            and sha256_file(rate_path) != fit_hash
        ):
            msg = f"{rate_path} changed after the fits, which used its xi."
            raise SystemExit(msg)

    if args.write_rate_table:
        sigma_pe = load_sigma_pe(args.sigma_pe or default_path("sigma-pe"))
        mass = summary["mass_keV"].to_numpy()
        masses = np.arange(math.floor(mass.min()), math.ceil(mass.max()) + 1.0)
        write_rate_table(
            build_rate_table(
                model,
                masses,
                sigma_pe,
                rho_dm_gev_cm3=args.rho_dm,
                mass_number=args.mass_number,
            ),
            rate_path,
            model=model,
            sigma_pe_source=sigma_pe.source,
            rho_dm_gev_cm3=args.rho_dm,
            mass_number=args.mass_number,
        )
        logger.info("Rate table written to %s.", rate_path)

    table = load_rate_table(rate_path)
    result = coupling_summary(summary, table, acceptance)

    outdir = args.outdir or args.limits_dir
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": outdir / f"coupling_limits_{model}.parquet",
        "record": outdir / f"coupling_limits_{model}.yaml",
        "plot": outdir / f"coupling_limits_{model}.png",
    }
    result.write_parquet(paths["summary"])
    channels = "absorption + Compton-like" if recorded_model else "absorption only"
    header = table_header(rate_path)
    write_yaml(
        {
            "model": model,
            "method": method,
            "conversion": (
                "g = sqrt(R90 / (365.25 * R_abs(m)))"
                if acceptance is None
                else "g = sqrt(R90 / (cut_acceptance(m) * 365.25 * R_abs(m)))"
            ),
            "cut_acceptance": None if acceptance is None else acceptance.record(),
            "systematics": record.get("systematics"),
            "channels_in_fit": channels,
            "rate_table": str(rate_path),
            "rate_table_header": header,
            "limits_dir": str(args.limits_dir),
            "grid_limits_dir": (
                None if args.grid_limits_dir is None else str(args.grid_limits_dir)
            ),
            "credibility": record.get("credibility"),
            "files": {name: path.name for name, path in paths.items()},
        },
        paths["record"],
    )
    credibility = record.get("credibility", 0.9)
    n_toys = record.get("n_toys")
    note = f"{channels}; rates: {rate_path.name}"
    if method == "stan":
        lines = record["masked_lines"]
        fig = plot_stan_coupling(
            result,
            model,
            peaks_keV=lines["peaks_keV"],
            half_width_keV=lines["half_width_keV"],
            grid=(None if grid is None else coupling_summary(grid, table, acceptance)),
            note=note,
            title=f"Expected {credibility:.0%} upper limit, Stan, {n_toys} toys",
            output_path=paths["plot"],
        )
    else:
        fig = plot_expected_coupling(
            result,
            model,
            note=note,
            title=f"Expected {credibility:.0%} upper limit, {n_toys} toys",
            output_path=paths["plot"],
        )
    plt.close(fig)
    logger.info("Outputs in %s.", outdir)


if __name__ == "__main__":
    main()
