# Copyright (C) 2026 Francesco Borra
#

r"""Absorption and dark Compton rates of bosonic DM in Ge, per unit coupling.

A non-relativistic ALP or dark photon of mass ``m`` is absorbed like a photon
of energy ``m`` (Pospelov, Ritz and Voloshin, PRD 78, 115012 (2008)):

    sigma_ae v / (sigma_pe c) = 3 m^2 g_ae^2 / (16 pi alpha m_e^2)   (ALP)
    sigma_V  v / (sigma_pe c) = kappa^2                               (dark photon)

with ``sigma_pe(m)`` the photoelectric cross section per atom. With the DM
number density ``rho_DM / m`` and ``N_A / A`` atoms per gram the rate is

    R_abs = K_ALP / A * g_ae^2  * (m / keV) * (sigma_pe / b)   per kg d
    R_abs = K_V   / A * kappa^2 * (keV / m) * (sigma_pe / b)   per kg d

``K`` is computed here from the constants: for ``rho_DM = 0.3 GeV/cm^3`` it
is ``1.467e19`` and ``4.68e23`` (the values of PandaX-4T, PRL 134, 071004).
GERDA's first search (PRL 125, 011801) uses the rounded ``1.2e19`` and
``4e23`` (``GERDA_PREFACTORS``, kept only for comparison); its second one
(EPJC 84, 940 (2024)) uses the exact values, as here.

Dark Compton scattering ``phi + e -> gamma + e`` follows Eqs. (7)-(10) of
EPJC 84, 940 (2024), adapted from Hochberg et al., arXiv:2109.08168. With
``N_e = 32`` electrons per Ge atom:

    R_C = K_C * f(m) * (N_e / A) * g_phi * (keV / m)   per kg d

    f_ALP(m) = m^2 (m + 2 m_e)^2 / (m + m_e)^4
    f_V(m)   = (m + 2 m_e) (m^2 + 2 m_e m + 2 m_e^2) / (m + m_e)^3

    K_C,ALP = K_V * alpha * lambda^2 / 4,   lambda = hbar / (m_e c)
    K_C,V   = K_V * sigma_T / 4             (sigma_T: Thomson cross section)

with ``lambda^2`` and ``sigma_T`` in barn: ``1.273e24`` and ``7.783e22`` for
``rho_DM = 0.3 GeV/cm^3`` (GERDA: ``1.27e24`` and ``7.79e22``). For
``m << m_e`` the dark-photon rate is the Thomson one.

The rates are per unit ``g_phi``: ``g_ae^2`` for an ALP and
``kappa^2 = alpha'/alpha`` for a dark photon, as in
``bosonic_dm.fitting.signal_models``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy import constants

from bosonic_dm.constants import M_E_KEV
from bosonic_dm.fitting.signal_models import RATE_TABLE_COLUMNS, get_signal_model

# Local DM density in GeV/cm^3 (GERDA and PandaX-4T).
RHO_DM_GEV_CM3 = 0.3

# Mass number of the enriched Ge detectors. sigma_pe per atom does not depend
# on the isotope, so only the atoms per kg change with it.
A_GE_ENRICHED = 76.0

# Electrons per Ge atom.
N_E_GE = 32

# Rounded Pospelov et al. prefactors used by GERDA in PRL 125, 011801, per kg d.
GERDA_PREFACTORS = {"alp": 1.2e19, "dark-photon": 4.0e23}

# Dark Compton prefactors of GERDA, EPJC 84, 940 (2024), Eqs. (7)-(8), per kg d.
GERDA_COMPTON_PREFACTORS = {"alp": 1.27e24, "dark-photon": 7.79e22}

SIGMA_PE_COLUMNS = ("energy_keV", "sigma_pe_b")

_BARN_CM2 = 1e-24
_BARN_M2 = 1e-28
_SECONDS_PER_DAY = 86400.0
_GRAMS_PER_KG = 1000.0
_KEV_PER_GEV = 1e6


def absorption_prefactor(
    model: str, *, rho_dm_gev_cm3: float = RHO_DM_GEV_CM3
) -> float:
    """Return ``K`` of the absorption rate, in 1/(kg d).

    ``R_abs = K / A * g_phi * (m/keV)^(+1 ALP, -1 dark photon) * (sigma_pe/b)``.

    Raises
    ------
    ValueError
        If ``model`` is unknown or ``rho_dm_gev_cm3`` is not positive.
    """
    name = get_signal_model(model).name
    if not rho_dm_gev_cm3 > 0:
        msg = f"rho_DM must be positive, got {rho_dm_gev_cm3}."
        raise ValueError(msg)
    alpha = constants.fine_structure
    c_cm_s = constants.c * 100.0
    # rho_DM / m * sigma_pe c * atoms per kg * seconds per day, for m = 1 keV,
    # sigma_pe = 1 b and A = 1.
    flux_term = (
        rho_dm_gev_cm3
        * _KEV_PER_GEV
        * c_cm_s
        * _BARN_CM2
        * constants.Avogadro
        * _GRAMS_PER_KG
        * _SECONDS_PER_DAY
    )
    if name == "alp":
        return flux_term * 3.0 / (16.0 * math.pi * alpha * M_E_KEV**2)
    return flux_term


def absorption_rate(
    model: str,
    mass_keV: float | np.ndarray,
    sigma_pe_b: float | np.ndarray,
    *,
    rho_dm_gev_cm3: float = RHO_DM_GEV_CM3,
    mass_number: float = A_GE_ENRICHED,
) -> np.ndarray:
    """Absorption rate per unit ``g_phi`` in 1/(kg d).

    Parameters
    ----------
    model
        ``"alp"`` or ``"dark-photon"``.
    mass_keV
        DM mass in keV.
    sigma_pe_b
        Photoelectric cross section per atom at ``mass_keV``, in barn.
    rho_dm_gev_cm3
        Local DM density.
    mass_number
        Mass number ``A`` of the target.
    """
    name = get_signal_model(model).name
    mass = np.asarray(mass_keV, dtype=float)
    sigma = np.asarray(sigma_pe_b, dtype=float)
    if np.any(mass <= 0) or np.any(sigma < 0) or not mass_number > 0:
        msg = "Masses and A must be positive and sigma_pe non-negative."
        raise ValueError(msg)
    k = absorption_prefactor(name, rho_dm_gev_cm3=rho_dm_gev_cm3) / mass_number
    mass_factor = mass if name == "alp" else 1.0 / mass
    return k * mass_factor * sigma


def compton_prefactor(model: str, *, rho_dm_gev_cm3: float = RHO_DM_GEV_CM3) -> float:
    """Return ``K_C`` of the dark Compton rate, in 1/(kg d).

    ``R_C = K_C * f(m) * (N_e / A) * g_phi * (keV/m)``.

    Raises
    ------
    ValueError
        If ``model`` is unknown or ``rho_dm_gev_cm3`` is not positive.
    """
    name = get_signal_model(model).name
    flux_term = absorption_prefactor("dark-photon", rho_dm_gev_cm3=rho_dm_gev_cm3)
    if name == "alp":
        compton_length_m = constants.hbar / (constants.m_e * constants.c)
        sigma_b = constants.fine_structure * compton_length_m**2 / _BARN_M2
    else:
        sigma_b = constants.value("Thomson cross section") / _BARN_M2
    return flux_term * sigma_b / 4.0


def compton_rate(
    model: str,
    mass_keV: float | np.ndarray,
    *,
    rho_dm_gev_cm3: float = RHO_DM_GEV_CM3,
    mass_number: float = A_GE_ENRICHED,
) -> np.ndarray:
    """Dark Compton rate per unit ``g_phi`` in 1/(kg d).

    Parameters
    ----------
    model
        ``"alp"`` or ``"dark-photon"``.
    mass_keV
        DM mass in keV.
    rho_dm_gev_cm3
        Local DM density.
    mass_number
        Mass number ``A`` of the target.
    """
    name = get_signal_model(model).name
    mass = np.asarray(mass_keV, dtype=float)
    if np.any(mass <= 0) or not mass_number > 0:
        msg = "Masses and A must be positive."
        raise ValueError(msg)
    k = compton_prefactor(name, rho_dm_gev_cm3=rho_dm_gev_cm3) * N_E_GE / mass_number
    me = M_E_KEV
    if name == "alp":
        factor = mass**2 * (mass + 2 * me) ** 2 / (mass + me) ** 4
    else:
        factor = (
            (mass + 2 * me) * (mass**2 + 2 * me * mass + 2 * me**2) / (mass + me) ** 3
        )
    return k * factor / mass


@dataclass(frozen=True)
class PhotoelectricTable:
    """Photoelectric cross section of Ge per atom, in barn."""

    energy_keV: np.ndarray
    sigma_pe_b: np.ndarray
    source: str = ""

    def __post_init__(self) -> None:
        if self.energy_keV.shape != self.sigma_pe_b.shape or self.energy_keV.ndim != 1:
            msg = "energy_keV and sigma_pe_b must be 1D arrays of equal length."
            raise ValueError(msg)
        if len(self.energy_keV) < 2:
            msg = "A photoelectric table needs at least two energies."
            raise ValueError(msg)
        if np.any(np.diff(self.energy_keV) <= 0):
            msg = (
                "Photoelectric energies must increase strictly; drop the "
                "duplicate rows XCOM writes at absorption edges."
            )
            raise ValueError(msg)
        if np.any(self.energy_keV <= 0) or np.any(self.sigma_pe_b <= 0):
            msg = "Photoelectric energies and cross sections must be positive."
            raise ValueError(msg)

    def at(self, energy_keV: float | np.ndarray) -> np.ndarray:
        """Interpolate log(sigma) linearly in log(E); no extrapolation.

        Raises
        ------
        ValueError
            If an energy is outside the table.
        """
        energy = np.asarray(energy_keV, dtype=float)
        lo, hi = self.energy_keV[0], self.energy_keV[-1]
        if np.any(energy < lo) or np.any(energy > hi):
            msg = f"Energies must be in the table range [{lo:g}, {hi:g}] keV."
            raise ValueError(msg)
        return np.exp(
            np.interp(np.log(energy), np.log(self.energy_keV), np.log(self.sigma_pe_b))
        )


def load_sigma_pe(path: str | Path) -> PhotoelectricTable:
    """Read a CSV with columns ``energy_keV, sigma_pe_b`` (``#`` comments).

    The values are the photoelectric absorption of Ge in barn/atom, e.g. from
    NIST XCOM (https://physics.nist.gov/PhysRefData/Xcom/html/xcom1.html,
    element Ge, unit b/atom, "Photoelectric absorption" column; XCOM energies
    are in MeV).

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
            f"Photoelectric table {path} not found. It needs columns "
            f"{', '.join(SIGMA_PE_COLUMNS)} (Ge, barn/atom, e.g. NIST XCOM)."
        )
        raise FileNotFoundError(msg)
    table = pl.read_csv(path, comment_prefix="#")
    missing = [c for c in SIGMA_PE_COLUMNS if c not in table.columns]
    if missing:
        msg = f"Photoelectric table {path} lacks columns {missing}."
        raise ValueError(msg)
    table = table.sort("energy_keV")
    return PhotoelectricTable(
        *(table[c].cast(pl.Float64).to_numpy() for c in SIGMA_PE_COLUMNS),
        source=str(path),
    )


def build_rate_table(
    model: str,
    masses_keV: Sequence[float] | np.ndarray,
    sigma_pe: PhotoelectricTable,
    *,
    rho_dm_gev_cm3: float = RHO_DM_GEV_CM3,
    mass_number: float = A_GE_ENRICHED,
) -> pl.DataFrame:
    """Rate table of ``model`` with the columns of ``signal_models.load_rate_table``."""
    masses = np.sort(np.asarray(masses_keV, dtype=float))
    rate_abs = absorption_rate(
        model,
        masses,
        sigma_pe.at(masses),
        rho_dm_gev_cm3=rho_dm_gev_cm3,
        mass_number=mass_number,
    )
    rate_c = compton_rate(
        model, masses, rho_dm_gev_cm3=rho_dm_gev_cm3, mass_number=mass_number
    )
    return pl.DataFrame(
        {
            RATE_TABLE_COLUMNS[0]: masses,
            RATE_TABLE_COLUMNS[1]: rate_abs,
            RATE_TABLE_COLUMNS[2]: rate_c,
        }
    )


def write_rate_table(
    table: pl.DataFrame,
    path: str | Path,
    *,
    model: str,
    sigma_pe_source: str,
    rho_dm_gev_cm3: float = RHO_DM_GEV_CM3,
    mass_number: float = A_GE_ENRICHED,
) -> Path:
    """Write ``table`` as CSV with a ``#`` header naming its inputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# {model} rates in 1/(kg d) per unit g_phi (bosonic_dm.physics.rates)",
        f"# rho_DM = {rho_dm_gev_cm3} GeV/cm^3, A = {mass_number}, "
        f"K = {absorption_prefactor(model, rho_dm_gev_cm3=rho_dm_gev_cm3):.4e}",
        f"# sigma_pe: {sigma_pe_source}",
        "# rate_compton: K_C = "
        f"{compton_prefactor(model, rho_dm_gev_cm3=rho_dm_gev_cm3):.4e}, "
        f"N_e = {N_E_GE}",
    ]
    with path.open("w") as handle:
        handle.write("\n".join(header) + "\n")
        table.write_csv(handle)
    return path
