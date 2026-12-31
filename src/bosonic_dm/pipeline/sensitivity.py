# Copyright (C) 2026 Francesco Borra
#

"""Inputs of the signal fit and of the expected-sensitivity study.

Everything is read from the pipeline outputs named by an analysis config: the
background fit of every group, the detector groups, the resolution dictionary
and the signal efficiency table.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dbetto import AttrsDict, Props

from bosonic_dm.config import AnalysisConfig
from bosonic_dm.efficiency import efficiency_table_path, load_efficiency_table
from bosonic_dm.fitting.signal_models import (
    SIGNAL_MODELS,
    get_signal_model,
    load_rate_table,
    rate_table_path,
)
from bosonic_dm.fitting.signal_template import (
    BackgroundPrediction,
    GroupEfficiency,
    combine_group_efficiencies,
    extend_efficiency,
    group_efficiency,
    load_background_prediction,
)
from bosonic_dm.fitting.systematics import SignalSystematics, load_signal_systematics
from bosonic_dm.pipeline.background import background_fit_dir, load_background_groups
from bosonic_dm.yaml_io import read_yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalInputs:
    """Per-group inputs of ``build_signal_window``, read from the pipeline."""

    backgrounds: dict[str, BackgroundPrediction]
    groups_dict: dict[str, Mapping]
    eres_dict: AttrsDict
    group_efficiencies: dict[str, GroupEfficiency]
    fit_dirs: dict[str, Path]
    efficiency_tables: tuple[Path, ...]
    signal_model: str | None = None
    rate_table: Path | None = None
    efficiency_extrapolate_to_keV: float | None = None

    @property
    def provenance(self) -> dict[str, object]:
        """Signal inputs for the output YAML."""
        interaction = (
            None
            if self.signal_model is not None
            else self.efficiency_tables[0].stem.removesuffix("_efficiency")
        )
        return {
            "interaction": interaction,
            "signal_model": self.signal_model,
            "rate_table": None if self.rate_table is None else str(self.rate_table),
            "efficiency_tables": [str(path) for path in self.efficiency_tables],
            "efficiency_extrapolate_to_keV": self.efficiency_extrapolate_to_keV,
        }

    @property
    def window_options(self) -> dict[str, object]:
        """Keyword arguments of ``build_signal_window`` and ``expected_limits``."""
        return {
            "eres_dict": self.eres_dict,
            "groups_dict": self.groups_dict,
            "group_efficiencies": self.group_efficiencies,
        }


def load_signal_inputs(
    config: AnalysisConfig,
    *,
    groups: Sequence[str] | None = None,
    interaction: str = "axio-electric",
    selection: str = "all",
    signal_model: str | None = None,
    rate_table: str | Path | None = None,
) -> SignalInputs:
    """Read the background fits, groups, resolution and efficiencies.

    Parameters
    ----------
    config
        Analysis configuration.
    groups
        Groups to use; default all groups in ``config.detector_groups``.
    interaction
        Interaction of the efficiency table, e.g. ``"axio-electric"``.
    selection
        Efficiency selection.
    signal_model
        Signal model of ``bosonic_dm.fitting.signal_models``, e.g.
        ``"dark-photon"``. When given, ``interaction`` is ignored and the
        absorption and Compton-like efficiencies are summed per group with
        the rate ratio of ``rate_table``.
    rate_table
        Rate table of the signal model; default
        ``signal_models.rate_table_path(config, signal_model)``.

    Returns
    -------
    SignalInputs
        The inputs, with the groups in the requested order.

    Raises
    ------
    ValueError
        If a requested group is not in ``config.detector_groups``.
    """
    groups_dict = load_background_groups(config)
    names = list(groups) if groups else list(groups_dict)
    missing = sorted(set(names) - set(groups_dict))
    if missing:
        msg = f"Groups not in {config.detector_groups}: {missing}."
        raise ValueError(msg)
    groups_dict = {name: groups_dict[name] for name in names}

    fit_dirs = {name: background_fit_dir(config, name) for name in names}
    backgrounds = {
        name: load_background_prediction(fit_dirs[name], group=name) for name in names
    }
    failed = [name for name, b in backgrounds.items() if not b.passed_diagnostics]
    if failed:
        logger.warning("Background fits that failed their diagnostics: %s", failed)

    eres_path = config.paths.inputs_root / "dictionaries" / "eres_dict.yaml"
    eres_dict = Props.read_from(str(eres_path))

    def efficiencies_of(name: str) -> tuple[Path, dict[str, GroupEfficiency]]:
        path = efficiency_table_path(config.paths.dictionaries_root, name)
        per_group = group_efficiency(
            load_efficiency_table(path), groups_dict, selection=selection
        )
        return path, {
            group: extend_efficiency(
                eff, config.efficiency_extrapolate_to_keV, group=f"{name}/{group}"
            )
            for group, eff in per_group.items()
        }

    if signal_model is None:
        table_path, efficiencies = efficiencies_of(interaction)
        return SignalInputs(
            backgrounds=backgrounds,
            groups_dict=groups_dict,
            eres_dict=eres_dict,
            group_efficiencies=efficiencies,
            fit_dirs=fit_dirs,
            efficiency_tables=(table_path,),
            efficiency_extrapolate_to_keV=config.efficiency_extrapolate_to_keV,
        )

    model = get_signal_model(signal_model)
    rate_path = (
        Path(rate_table)
        if rate_table is not None
        else rate_table_path(config, model.name)
    )
    rates = load_rate_table(rate_path)
    abs_path, absorption = efficiencies_of(model.absorption)
    compton_path, compton = efficiencies_of(model.compton)
    combined = {
        name: combine_group_efficiencies(
            absorption[name], compton[name], rates.mass_keV, rates.xi, group=name
        )
        for name in names
    }
    return SignalInputs(
        backgrounds=backgrounds,
        groups_dict=groups_dict,
        eres_dict=eres_dict,
        group_efficiencies=combined,
        fit_dirs=fit_dirs,
        efficiency_tables=(abs_path, compton_path),
        signal_model=model.name,
        rate_table=rate_path,
        efficiency_extrapolate_to_keV=config.efficiency_extrapolate_to_keV,
    )


def parse_masses(text: str) -> np.ndarray:
    """Parse a comma-separated list of masses and ``start:stop:step`` ranges.

    Parameters
    ----------
    text
        Items separated by commas; each is a number or ``start:stop:step``
        (stop included), e.g. ``"123,150,200:400:10,1020"``.

    Returns
    -------
    numpy.ndarray
        Sorted unique masses in keV.

    Raises
    ------
    argparse.ArgumentTypeError
        If a range is malformed or empty.
    """
    masses: list[float] = []
    for item in (part.strip() for part in text.split(",")):
        if not item:
            continue
        if ":" in item:
            try:
                start, stop, step = (float(part) for part in item.split(":"))
            except ValueError as err:
                msg = f"Invalid mass range {item!r}."
                raise argparse.ArgumentTypeError(msg) from err
            if step <= 0 or stop < start:
                msg = f"Invalid mass range {item!r}."
                raise argparse.ArgumentTypeError(msg)
            masses.extend(np.round(np.arange(start, stop + 0.5 * step, step), 9))
        else:
            masses.append(float(item))
    return np.unique(np.round(np.asarray(masses, dtype=float), 9))


def usable_masses(
    masses: np.ndarray,
    backgrounds: Mapping[str, BackgroundPrediction],
    efficiency_ranges: Mapping[str, tuple[float, float]],
    half_width_keV: float,
) -> np.ndarray:
    """Drop masses outside the simulated range or too close to the fit edges."""
    edges = next(iter(backgrounds.values())).bin_edges
    low = max(
        [edges[0] + half_width_keV] + [lo for lo, _ in efficiency_ranges.values()]
    )
    high = min(
        [edges[-1] - half_width_keV] + [hi for _, hi in efficiency_ranges.values()]
    )
    keep = (masses >= low) & (masses <= high)
    if not keep.all():
        logger.warning(
            "Dropped %d masses outside [%g, %g] keV (simulated range and fit range).",
            int((~keep).sum()),
            low,
            high,
        )
    return masses[keep]


@dataclass(frozen=True)
class MaskedLines:
    """Gamma lines masked in the background fit and the mask half-width."""

    peaks_keV: tuple[float, ...]
    half_width_keV: float

    def contains(self, masses_keV: Sequence[float] | np.ndarray) -> np.ndarray:
        """Whether each mass is within the half-width of a line (inclusive)."""
        masses = np.asarray(masses_keV, dtype=float)
        if not self.peaks_keV:
            return np.zeros(masses.shape, dtype=bool)
        distance = np.abs(masses[..., None] - np.asarray(self.peaks_keV))
        return (distance <= self.half_width_keV).any(axis=-1)


def load_masked_lines(fit_dirs: Mapping[str, Path]) -> MaskedLines:
    """Read the masked lines recorded by the background fits.

    Parameters
    ----------
    fit_dirs
        Background-fit directory of every group, containing ``summary.yaml``.

    Raises
    ------
    ValueError
        If a fit does not record its lines, or the groups differ.
    """
    found: dict[str, MaskedLines] = {}
    for name, directory in fit_dirs.items():
        path = Path(directory) / "summary.yaml"
        provenance = read_yaml(path).get("provenance") or {}
        if "peaks_keV" not in provenance or "exclusion_width_keV" not in provenance:
            msg = f"{path} does not record the masked gamma lines."
            raise ValueError(msg)
        found[name] = MaskedLines(
            peaks_keV=tuple(sorted(float(p) for p in provenance["peaks_keV"])),
            half_width_keV=float(provenance["exclusion_width_keV"]),
        )
    if len(set(found.values())) != 1:
        msg = f"The background fits do not mask the same gamma lines: {found}."
        raise ValueError(msg)
    return next(iter(found.values()))


def exclude_masked_masses(masses: np.ndarray, lines: MaskedLines) -> np.ndarray:
    """Drop the masses within the mask half-width of a masked gamma line."""
    masked = lines.contains(masses)
    if masked.any():
        logger.info(
            "Excluded %d masses within %g keV of the masked lines %s keV.",
            int(masked.sum()),
            lines.half_width_keV,
            list(lines.peaks_keV),
        )
    return masses[~masked]


def add_signal_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--interaction``, ``--signal-model`` and ``--rate-table``.

    ``--interaction`` fits one simulated channel; ``--signal-model`` sums the
    absorption and Compton-like channels of a model (``signal_models``). The
    two are mutually exclusive. Call ``check_signal_arguments`` after parsing.
    """
    signal = parser.add_mutually_exclusive_group()
    signal.add_argument(
        "--interaction",
        default="axio-electric",
        help="Single simulated channel, e.g. axio-electric or dark-compton.",
    )
    signal.add_argument(
        "--signal-model",
        choices=sorted(SIGNAL_MODELS),
        default=None,
        help="Sum absorption and Compton-like efficiencies with the model rate ratio.",
    )
    parser.add_argument(
        "--rate-table",
        type=Path,
        default=None,
        help="Rate table of --signal-model; default <inputs>/theory/<model>_rates.csv.",
    )


def add_systematics_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--systematics``, the file of the signal uncertainties."""
    parser.add_argument(
        "--systematics",
        type=Path,
        default=None,
        metavar="FILE",
        help="Marginalise the signal efficiency, energy scale and resolution with "
        "the uncertainties of this file (configs/signal_systematics.yaml).",
    )


def load_systematics_argument(path: Path | None) -> SignalSystematics | None:
    """Systematics of ``--systematics``; a source without a value is logged."""
    if path is None:
        return None
    systematics = load_signal_systematics(path)
    if systematics.missing:
        logger.warning("%s has no value for %s.", path, systematics.missing)
    return systematics


def check_signal_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject ``--rate-table`` without ``--signal-model``."""
    if args.rate_table is not None and args.signal_model is None:
        parser.error("--rate-table needs --signal-model.")


def signal_kwargs(args: argparse.Namespace) -> dict[str, object]:
    """Keyword arguments of ``load_signal_inputs`` from the parsed arguments."""
    return {
        "interaction": args.interaction,
        "signal_model": args.signal_model,
        "rate_table": args.rate_table,
    }


def signal_provenance(args: argparse.Namespace) -> dict[str, object]:
    """Signal choice for the output YAML: interaction or model and rate table."""
    if args.signal_model is None:
        return {"interaction": args.interaction, "signal_model": None}
    return {
        "interaction": None,
        "signal_model": args.signal_model,
        "rate_table": None if args.rate_table is None else str(args.rate_table),
    }
