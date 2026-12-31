# Copyright (C) 2026 Francesco Borra
#

r"""DM signal models that sum the absorption and Compton-like channels.

A bosonic DM candidate ``phi`` (an ALP or a dark photon) of mass ``m``
deposits about ``m`` in a detector through two processes: absorption, where
one electron carries the energy (simulated as ``axio-electric``), and the
Compton-like process ``phi + e -> gamma + e`` (simulated as
``dark-compton``). Both give a peak at ``m`` in the same data, so their
expected counts add. For detector group ``g`` the combined efficiency is

    eps_phi,g(m) = eps_abs,g(m) + xi_phi(m) * eps_C,g(m),
    xi_phi(m)    = R_C,phi(m) / R_abs,phi(m),

where ``R_abs`` and ``R_C`` are the theory interaction rates per unit
coupling. With this efficiency the fitted rate ``R`` is the absorption rate,
and the coupling follows as ``g_phi = R / (365.25 * R_abs)`` with ``R`` in
counts/(kg yr) and ``R_abs`` in 1/(kg d). ``g_phi`` is ``g_ae**2`` for an ALP
and ``alpha'/alpha`` for a dark photon.

The rates are read from a CSV table with columns ``mass_keV``, ``rate_abs``
and ``rate_compton``, both rates in 1/(kg d) per unit ``g_phi``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from bosonic_dm.fitting.signal_template import interpolate_efficiency

if TYPE_CHECKING:
    from bosonic_dm.config import AnalysisConfig
    from bosonic_dm.fitting.systematics import CutAcceptance


@dataclass(frozen=True)
class SignalModel:
    """Interactions whose efficiency tables a signal model sums."""

    name: str
    absorption: str = "axio-electric"
    compton: str = "dark-compton"


# The simulated kinematics do not depend on the model: absorption gives one
# electron of energy m, and the Compton-like process an electron and a photon
# with fixed energies (``utils.calculate_energies``) and isotropic directions.
# Only the rate ratio xi differs between models.
SIGNAL_MODELS: dict[str, SignalModel] = {
    name: SignalModel(name) for name in ("alp", "dark-photon")
}

RATE_TABLE_COLUMNS = ("mass_keV", "rate_abs", "rate_compton")


def get_signal_model(name: str) -> SignalModel:
    """Return the signal model called ``name``.

    Raises
    ------
    ValueError
        If ``name`` is not in ``SIGNAL_MODELS``.
    """
    try:
        return SIGNAL_MODELS[name]
    except KeyError:
        msg = f"Unknown signal model {name!r}; choose one of {sorted(SIGNAL_MODELS)}."
        raise ValueError(msg) from None


def rate_table_path(config: AnalysisConfig, model: str) -> Path:
    """Return the default rate table: ``<inputs>/theory/<model>_rates.csv``."""
    return config.paths.inputs_root / "theory" / f"{model}_rates.csv"


@dataclass(frozen=True)
class RateTable:
    """Theory rates per unit coupling of one model, in 1/(kg d)."""

    mass_keV: np.ndarray
    rate_abs: np.ndarray
    rate_compton: np.ndarray

    def __post_init__(self) -> None:
        arrays = (self.mass_keV, self.rate_abs, self.rate_compton)
        if any(a.ndim != 1 for a in arrays) or len({a.shape for a in arrays}) != 1:
            msg = "Rate table columns must be 1D arrays of equal length."
            raise ValueError(msg)
        if len(self.mass_keV) < 2:
            msg = "A rate table needs at least two masses."
            raise ValueError(msg)
        if np.any(np.diff(self.mass_keV) <= 0):
            msg = "Rate table masses must increase strictly."
            raise ValueError(msg)
        if not (np.all(np.isfinite(self.rate_abs)) and np.all(self.rate_abs > 0)):
            msg = "rate_abs must be finite and positive."
            raise ValueError(msg)
        if not (
            np.all(np.isfinite(self.rate_compton)) and np.all(self.rate_compton >= 0)
        ):
            msg = "rate_compton must be finite and non-negative."
            raise ValueError(msg)

    @property
    def xi(self) -> np.ndarray:
        """Ratio ``rate_compton / rate_abs`` at the table masses."""
        return self.rate_compton / self.rate_abs

    def xi_at(self, mass_keV: float) -> float:
        """Interpolate ``xi`` linearly; no extrapolation."""
        return interpolate_efficiency(self.mass_keV, self.xi, mass_keV)

    def rate_abs_at(self, mass_keV: float) -> float:
        """Interpolate ``rate_abs`` linearly; no extrapolation."""
        return interpolate_efficiency(self.mass_keV, self.rate_abs, mass_keV)


def load_rate_table(path: str | Path) -> RateTable:
    """Read a rate table CSV with columns ``mass_keV, rate_abs, rate_compton``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If a column is missing or the values are invalid.
    """
    path = Path(path)
    if not path.is_file():
        msg = (
            f"Rate table {path} not found. It needs columns "
            f"{', '.join(RATE_TABLE_COLUMNS)}, rates in 1/(kg d) per unit coupling."
        )
        raise FileNotFoundError(msg)
    table = pl.read_csv(path, comment_prefix="#")
    missing = [c for c in RATE_TABLE_COLUMNS if c not in table.columns]
    if missing:
        msg = f"Rate table {path} lacks columns {missing}."
        raise ValueError(msg)
    table = table.sort("mass_keV")
    return RateTable(
        *(table[c].cast(pl.Float64).to_numpy() for c in RATE_TABLE_COLUMNS)
    )


def require_compton_rate(path: str | Path) -> None:
    """Refuse a rate table that makes a combined signal absorption only.

    Raises
    ------
    ValueError
        If ``rate_compton`` is zero at every mass of the table.
    """
    if not np.any(load_rate_table(path).rate_compton > 0):
        msg = (
            f"rate_compton is zero in {path}, so limits computed with "
            "--signal-model and this table are absorption only. Write the table "
            "again and rerun the fits."
        )
        raise ValueError(msg)


DAYS_PER_YEAR = 365.25

# Columns of ``ExpectedLimits.summary`` that are rate limits.
RATE_LIMIT_PREFIX = "r90"
COUPLING_LIMIT_PREFIX = "g90"


def coupling_from_rate(
    rate: float | np.ndarray,
    mass_keV: float | np.ndarray,
    table: RateTable,
) -> np.ndarray:
    """Convert an absorption-rate limit to a coupling limit.

    ``g = sqrt(R / (365.25 * R_abs(m)))``: ``g_ae`` for an ALP, ``kappa`` for
    a dark photon. ``R`` is in counts/(kg yr), ``R_abs`` (``table``) in
    1/(kg d) per unit ``g_phi = g**2``. The map is monotonic, so quantiles of
    ``R`` map to the same quantiles of ``g``.

    Raises
    ------
    ValueError
        If a mass is outside the table or a rate is negative.
    """
    rate_arr, mass_arr = np.broadcast_arrays(
        np.asarray(rate, dtype=float), np.asarray(mass_keV, dtype=float)
    )
    if np.any(rate_arr < 0):
        msg = "Rate limits must be non-negative."
        raise ValueError(msg)
    rate_abs = np.array([table.rate_abs_at(float(m)) for m in mass_arr.ravel()])
    g_phi = rate_arr / (DAYS_PER_YEAR * rate_abs.reshape(mass_arr.shape))
    return np.sqrt(g_phi)


def coupling_summary(
    summary: pl.DataFrame,
    table: RateTable,
    cut_acceptance: CutAcceptance | None = None,
) -> pl.DataFrame:
    """Add a ``g90_*`` coupling column for every ``r90_*`` column of ``summary``.

    ``summary`` is ``ExpectedLimits.summary`` (rates in counts/(kg yr)). An
    ``r90_<x>_mcse`` column is propagated linearly from ``r90_<x>``:
    ``sigma_g = g * sigma_R / (2 R)``. Masses outside ``table`` raise
    ``ValueError``.

    The ``r90_*`` columns are those of the fit. With ``cut_acceptance``, the
    couplings come from ``r90 / acceptance(m)``, because the simulated
    efficiencies of the fit do not contain those cuts, and the factor is stored
    in the column ``cut_acceptance``.
    """
    mass = summary["mass_keV"].to_numpy()
    factor = np.ones(mass.shape) if cut_acceptance is None else cut_acceptance.at(mass)
    prefix = f"{RATE_LIMIT_PREFIX}_"
    names = [
        name
        for name in summary.columns
        if name.startswith(prefix) and summary[name].dtype.is_numeric()
    ]
    limits = {
        name: coupling_from_rate(summary[name].to_numpy() / factor, mass, table)
        for name in names
        if not name.endswith("_mcse")
    }
    columns = {**limits}
    for name in names:
        center = name.removesuffix("_mcse")
        if name.endswith("_mcse") and center in limits:
            rate = summary[center].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                columns[name] = limits[center] * summary[name].to_numpy() / (2 * rate)
    if cut_acceptance is not None:
        summary = summary.with_columns(pl.Series("cut_acceptance", factor))
    return summary.with_columns(
        pl.Series(COUPLING_LIMIT_PREFIX + name.removeprefix(RATE_LIMIT_PREFIX), values)
        for name, values in columns.items()
    )
