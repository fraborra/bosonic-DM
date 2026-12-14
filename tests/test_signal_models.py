# Copyright (C) 2026 Francesco Borra
#

"""Signal models that sum the absorption and Compton-like efficiencies."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from bosonic_dm.fitting.signal_models import (
    SIGNAL_MODELS,
    RateTable,
    get_signal_model,
    load_rate_table,
)
from bosonic_dm.fitting.signal_template import (
    GroupEfficiency,
    combine_group_efficiencies,
)


def _eff(energies, values, unc=0.01, exposure=3.0) -> GroupEfficiency:
    energies = np.asarray(energies, dtype=float)
    return GroupEfficiency(
        energies,
        np.asarray(values, dtype=float),
        np.full(energies.shape, unc),
        np.full(energies.shape, exposure),
    )


def test_both_models_sum_axio_electric_and_dark_compton() -> None:
    assert set(SIGNAL_MODELS) == {"alp", "dark-photon"}
    model = get_signal_model("dark-photon")
    assert (model.absorption, model.compton) == ("axio-electric", "dark-compton")
    with pytest.raises(ValueError, match="Unknown signal model"):
        get_signal_model("scalar")


def test_zero_xi_gives_the_absorption_efficiency() -> None:
    absorption = _eff([100, 200, 300], [0.6, 0.5, 0.4])
    compton = _eff([100, 200, 300], [0.2, 0.3, 0.3])
    combined = combine_group_efficiencies(absorption, compton, [100, 300], [0, 0])
    np.testing.assert_allclose(combined.efficiency, absorption.efficiency)
    np.testing.assert_allclose(combined.efficiency_unc, absorption.efficiency_unc)
    np.testing.assert_allclose(combined.exposure_kg_yr, absorption.exposure_kg_yr)


def test_combination_sums_with_xi_on_the_common_grid() -> None:
    absorption = _eff([100, 200, 300, 400], [0.6, 0.5, 0.4, 0.3], unc=0.03)
    compton = _eff([150, 250, 350], [0.2, 0.3, 0.4], unc=0.04)
    combined = combine_group_efficiencies(absorption, compton, [100, 400], [1.0, 4.0])
    # Union of both grids inside the common range [150, 350] keV.
    np.testing.assert_allclose(combined.energies_keV, [150, 200, 250, 300, 350])
    eps, unc, _ = combined.at(250)
    xi = 1.0 + 3.0 * (250 - 100) / 300
    assert eps == pytest.approx(0.45 + xi * 0.3)
    assert unc == pytest.approx(np.hypot(0.03, xi * 0.04))


def test_disjoint_ranges_are_rejected() -> None:
    absorption = _eff([100, 200], [0.5, 0.5])
    compton = _eff([300, 400], [0.3, 0.3])
    with pytest.raises(ValueError, match="share no mass range"):
        combine_group_efficiencies(absorption, compton, [100, 400], [1, 1])


def test_different_exposures_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    absorption = _eff([100, 200], [0.5, 0.5], exposure=3.0)
    compton = _eff([100, 200], [0.3, 0.3], exposure=3.3)
    with caplog.at_level(logging.WARNING):
        combined = combine_group_efficiencies(absorption, compton, [100, 200], [1, 1])
    assert "exposures differ" in caplog.text
    np.testing.assert_allclose(combined.exposure_kg_yr, 3.0)


def test_rate_table_round_trip_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "rates.csv"
    path.write_text(
        "# rates in 1/(kg d)\nmass_keV,rate_abs,rate_compton\n"
        "400,2.0,8.0\n200,4.0,2.0\n",
        encoding="utf-8",
    )
    table = load_rate_table(path)
    np.testing.assert_allclose(table.mass_keV, [200, 400])
    np.testing.assert_allclose(table.xi, [0.5, 4.0])
    assert table.xi_at(300) == pytest.approx(2.25)
    assert table.rate_abs_at(300) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="outside the simulated range"):
        table.xi_at(500)
    with pytest.raises(FileNotFoundError, match="rate_compton"):
        load_rate_table(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="positive"):
        RateTable(np.array([1.0, 2.0]), np.array([1.0, 0.0]), np.array([0.0, 0.0]))
