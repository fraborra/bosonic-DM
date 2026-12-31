# Copyright (C) 2026 Francesco Borra
#

"""Systematic uncertainties of the signal and acceptances of the data cuts.

The signal response has three nuisance parameters, common to all detector
groups:

- ``e``, a factor on the efficiency, with prior ``Normal(1, efficiency_sd)``
  truncated to ``e > 0``;
- ``delta``, a shift of the peak, with prior ``Normal(0, energy_scale_sd_keV)``;
- ``w``, a change of the group FWHM, with prior ``Normal(0, fwhm_sd_keV)``.

They are marginalised in the fit (``signal_fit``). The cut acceptances are
something else: they correct the central value of the efficiency, once, when
the rate limit is converted to a coupling (``scripts/coupling_limits.py``).
Both are read from one YAML file, ``configs/signal_systematics.yaml``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from bosonic_dm.yaml_io import read_yaml

SCHEMA_VERSION = 1
ENERGY_SCALE = "energy_scale"
FWHM = "fwhm"


def _nonnegative(name: str, value: object) -> float:
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number) or number < 0:
        msg = f"{name} must be finite and nonnegative; got {value}."
        raise ValueError(msg)
    return number


@dataclass(frozen=True)
class SignalSystematics:
    """Prior standard deviations of the signal nuisance parameters.

    Attributes
    ----------
    efficiency_relative_sd
        Relative uncertainty of the efficiency per source; ``None`` for a
        source that is not measured yet, which is left out of the sum.
    energy_scale_sd_keV
        Standard deviation of the peak shift.
    fwhm_sd_keV
        Standard deviation of the FWHM change.
    """

    efficiency_relative_sd: Mapping[str, float | None] = field(default_factory=dict)
    energy_scale_sd_keV: float = 0.0
    fwhm_sd_keV: float = 0.0

    def __post_init__(self) -> None:
        for name, value in self.efficiency_relative_sd.items():
            if value is not None:
                _nonnegative(name, value)
        _nonnegative("energy_scale_sd_keV", self.energy_scale_sd_keV)
        _nonnegative("fwhm_sd_keV", self.fwhm_sd_keV)

    @property
    def efficiency_sd(self) -> float:
        """Relative uncertainty of the efficiency, sources in quadrature."""
        values = [v for v in self.efficiency_relative_sd.values() if v is not None]
        return float(np.sqrt(np.sum(np.square(values)))) if values else 0.0

    @property
    def missing(self) -> list[str]:
        """Efficiency sources without a value."""
        return [k for k, v in self.efficiency_relative_sd.items() if v is None]

    @property
    def sources(self) -> list[str]:
        """Names accepted by ``only``."""
        return [*self.efficiency_relative_sd, ENERGY_SCALE, FWHM]

    def only(self, source: str) -> SignalSystematics:
        """Return a copy with ``source`` alone, the others set to zero.

        Raises
        ------
        ValueError
            If the source is unknown or has no value.
        """
        if source not in self.sources:
            msg = f"Unknown systematic {source!r}; choose among {self.sources}."
            raise ValueError(msg)
        if source in self.missing:
            msg = f"The systematic {source!r} has no value yet."
            raise ValueError(msg)
        return replace(
            self,
            efficiency_relative_sd={
                name: value if name == source else 0.0
                for name, value in self.efficiency_relative_sd.items()
            },
            energy_scale_sd_keV=(
                self.energy_scale_sd_keV if source == ENERGY_SCALE else 0.0
            ),
            fwhm_sd_keV=self.fwhm_sd_keV if source == FWHM else 0.0,
        )

    def record(self) -> dict[str, Any]:
        """Plain values for the output YAML files."""
        return {
            "efficiency_relative_sd": dict(self.efficiency_relative_sd),
            "energy_scale_sd_keV": self.energy_scale_sd_keV,
            "fwhm_sd_keV": self.fwhm_sd_keV,
        }


@dataclass(frozen=True)
class CutAcceptance:
    """Acceptance of the cuts that the simulated efficiencies do not contain.

    ``quality_cuts`` is one number, or a table ``(energies_keV, values)`` that
    is interpolated linearly and constant outside its range.
    """

    lar_veto: float
    quality_cuts: float | tuple[tuple[float, ...], tuple[float, ...]]

    def __post_init__(self) -> None:
        values = [self.lar_veto]
        if isinstance(self.quality_cuts, tuple):
            energies, acceptances = self.quality_cuts
            if len(energies) != len(acceptances) or len(energies) == 0:
                msg = "quality_cuts needs as many acceptances as energies."
                raise ValueError(msg)
            if np.any(np.diff(energies) <= 0):
                msg = "The energies of quality_cuts must increase strictly."
                raise ValueError(msg)
            values.extend(acceptances)
        else:
            values.append(self.quality_cuts)
        if not all(np.isfinite(v) and 0 < v <= 1 for v in values):
            msg = f"Cut acceptances must lie in (0, 1]; got {values}."
            raise ValueError(msg)

    def at(self, mass_keV: float | np.ndarray) -> np.ndarray:
        """Product of the acceptances at each mass."""
        mass = np.asarray(mass_keV, dtype=float)
        if isinstance(self.quality_cuts, tuple):
            quality = np.interp(mass, *self.quality_cuts)
        else:
            quality = np.full(mass.shape, self.quality_cuts)
        return self.lar_veto * quality

    def record(self) -> dict[str, Any]:
        """Plain values for the output YAML files."""
        quality: Any = self.quality_cuts
        if isinstance(quality, tuple):
            quality = {"energy_keV": list(quality[0]), "acceptance": list(quality[1])}
        return {"lar_veto": self.lar_veto, "quality_cuts": quality}


def _read(path: str | Path) -> Mapping[str, Any]:
    data = read_yaml(path)
    if not isinstance(data, Mapping) or data.get("schema_version") != SCHEMA_VERSION:
        msg = f"{path} is not a signal-systematics file of version {SCHEMA_VERSION}."
        raise ValueError(msg)
    return data


def load_signal_systematics(path: str | Path) -> SignalSystematics:
    """Read the uncertainties from ``configs/signal_systematics.yaml``.

    Raises
    ------
    ValueError
        If the file has another layout, or a value is negative.
    """
    data = _read(path)
    try:
        return SignalSystematics(
            efficiency_relative_sd={
                str(name): None if value is None else float(value)
                for name, value in data["efficiency_relative_sd"].items()
            },
            energy_scale_sd_keV=float(data["energy_scale_sd_keV"]),
            fwhm_sd_keV=float(data["fwhm_sd_keV"]),
        )
    except KeyError as err:
        msg = f"{path} has no {err}."
        raise ValueError(msg) from err


def load_cut_acceptance(path: str | Path) -> CutAcceptance:
    """Read the cut acceptances from ``configs/signal_systematics.yaml``.

    Raises
    ------
    ValueError
        If the file has another layout, or an acceptance is missing or outside
        (0, 1].
    """
    values = _read(path).get("cut_acceptance") or {}
    missing = [k for k in ("lar_veto", "quality_cuts") if values.get(k) is None]
    if missing:
        msg = f"{path} has no cut acceptance for {missing}."
        raise ValueError(msg)
    quality = values["quality_cuts"]
    if isinstance(quality, Mapping):
        quality = (
            tuple(float(e) for e in quality["energy_keV"]),
            tuple(float(a) for a in quality["acceptance"]),
        )
    else:
        quality = float(quality)
    return CutAcceptance(lar_veto=float(values["lar_veto"]), quality_cuts=quality)
