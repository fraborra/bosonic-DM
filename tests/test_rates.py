# Copyright (C) 2026 Francesco Borra
#

"""Absorption rates, the rate-to-coupling conversion and its script."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bosonic_dm.fitting.signal_models import (
    RateTable,
    coupling_from_rate,
    coupling_summary,
    load_rate_table,
)
from bosonic_dm.physics.rates import (
    GERDA_PREFACTORS,
    PhotoelectricTable,
    absorption_prefactor,
    absorption_rate,
    build_rate_table,
    load_sigma_pe,
    write_rate_table,
)
from bosonic_dm.plotting.sensitivity import plot_expected_coupling
from bosonic_dm.yaml_io import read_yaml, write_yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "coupling_limits.py"
_spec = importlib.util.spec_from_file_location("coupling_limits", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def _power_law_sigma(energies: np.ndarray) -> PhotoelectricTable:
    """sigma_pe = 45 b * (E / 100 keV)^-3, a rough Ge shape."""
    return PhotoelectricTable(energies, 45.0 * (energies / 100.0) ** -3)


def test_prefactors_match_pandax_and_exceed_gerda() -> None:
    alp = absorption_prefactor("alp")
    dark_photon = absorption_prefactor("dark-photon")
    assert alp == pytest.approx(1.467e19, rel=1e-3)
    assert dark_photon == pytest.approx(4.68e23, rel=1e-3)
    assert alp / GERDA_PREFACTORS["alp"] == pytest.approx(1.22, abs=0.005)
    assert dark_photon / GERDA_PREFACTORS["dark-photon"] == pytest.approx(
        1.17, abs=0.005
    )
    assert absorption_prefactor("alp", rho_dm_gev_cm3=0.6) == pytest.approx(2 * alp)
    with pytest.raises(ValueError, match="rho_DM"):
        absorption_prefactor("alp", rho_dm_gev_cm3=0.0)


def test_absorption_rate_scales_with_mass_and_a() -> None:
    mass = np.array([100.0, 200.0])
    alp = absorption_rate("alp", mass, 1.0, mass_number=76.0)
    dark_photon = absorption_rate("dark-photon", mass, 1.0, mass_number=76.0)
    assert alp[1] / alp[0] == pytest.approx(2.0)
    assert dark_photon[1] / dark_photon[0] == pytest.approx(0.5)
    assert alp[0] == pytest.approx(absorption_prefactor("alp") / 76.0 * 100.0)
    with pytest.raises(ValueError, match="Unknown signal model"):
        absorption_rate("axion", mass, 1.0)


def test_photoelectric_table_interpolates_log_log(tmp_path: Path) -> None:
    energies = np.array([50.0, 100.0, 400.0, 1000.0])
    table = _power_law_sigma(energies)
    assert table.at(200.0) == pytest.approx(45.0 / 8.0)
    with pytest.raises(ValueError, match="table range"):
        table.at(20.0)
    with pytest.raises(ValueError, match="duplicate rows"):
        PhotoelectricTable(np.array([1.0, 1.0, 2.0]), np.ones(3))

    path = tmp_path / "sigma.csv"
    path.write_text("# Ge, NIST XCOM\nenergy_keV,sigma_pe_b\n100,45\n50,360\n")
    loaded = load_sigma_pe(path)
    np.testing.assert_allclose(loaded.energy_keV, [50.0, 100.0])
    assert loaded.source == str(path)
    with pytest.raises(FileNotFoundError, match="NIST XCOM"):
        load_sigma_pe(tmp_path / "missing.csv")


def test_rate_table_round_trip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sigma = _power_law_sigma(np.array([50.0, 1000.0]))
    masses = np.arange(100.0, 111.0)
    with caplog.at_level(logging.WARNING):
        frame = build_rate_table("alp", masses, sigma)
    assert "not implemented" in caplog.text
    path = write_rate_table(
        frame, tmp_path / "theory" / "alp_rates.csv", model="alp", sigma_pe_source="x"
    )
    assert path.read_text().startswith("# alp rates")
    table = load_rate_table(path)
    np.testing.assert_allclose(table.mass_keV, masses)
    np.testing.assert_allclose(table.rate_abs, frame["rate_abs"].to_numpy())
    np.testing.assert_array_equal(table.rate_compton, 0.0)


def _table() -> RateTable:
    mass = np.array([100.0, 200.0, 300.0])
    return RateTable(mass, np.array([1e19, 2e19, 4e19]), np.zeros(3))


def test_coupling_from_rate_inverts_the_rate() -> None:
    table = _table()
    g = np.array([1e-12, 3e-12])
    mass = np.array([100.0, 250.0])
    rate = 365.25 * np.array([1e19, 3e19]) * g**2
    np.testing.assert_allclose(coupling_from_rate(rate, mass, table), g)
    with pytest.raises(ValueError, match="outside"):
        coupling_from_rate(1.0, 400.0, table)
    with pytest.raises(ValueError, match="non-negative"):
        coupling_from_rate(-1.0, 100.0, table)


def _summary() -> pl.DataFrame:
    mass = np.array([100.0, 200.0, 300.0])
    columns = {"mass_keV": mass}
    for name, scale in (
        ("q025", 0.5),
        ("q16", 0.7),
        ("median", 1.0),
        ("q84", 1.4),
        ("q975", 2.0),
        ("asimov", 1.0),
    ):
        columns[f"r90_{name}"] = scale * np.array([10.0, 8.0, 6.0])
    columns["r90_median_mcse"] = np.array([0.2, 0.1, 0.0])
    columns["near_masked_line"] = np.array([False, True, False])
    return pl.DataFrame(columns)


def test_coupling_summary_maps_quantiles_and_mcse() -> None:
    summary = coupling_summary(_summary(), _table())
    expected = coupling_from_rate(
        summary["r90_median"].to_numpy(), summary["mass_keV"].to_numpy(), _table()
    )
    np.testing.assert_allclose(summary["g90_median"].to_numpy(), expected)
    assert (summary["g90_q025"] < summary["g90_median"]).all()
    assert (summary["g90_median"] < summary["g90_q975"]).all()
    np.testing.assert_allclose(
        summary["g90_median_mcse"].to_numpy(),
        expected * np.array([0.2, 0.1, 0.0]) / (2 * np.array([10.0, 8.0, 6.0])),
    )


def test_plot_expected_coupling_writes_png(tmp_path: Path) -> None:
    summary = coupling_summary(_summary(), _table())
    out = tmp_path / "g.png"
    fig = plot_expected_coupling(
        summary, "alp", note="absorption only", output_path=out
    )
    assert out.is_file()
    assert "g_{ae}" in fig.axes[0].get_ylabel()
    with pytest.raises(ValueError, match="Unknown model"):
        plot_expected_coupling(summary, "axion")


def _limits_dir(tmp_path: Path, signal_model: str | None = None) -> Path:
    limits = tmp_path / "limits"
    limits.mkdir(parents=True)
    _summary().write_parquet(limits / "expected_limits.parquet")
    write_yaml(
        {
            "credibility": 0.9,
            "n_toys": 10,
            "inputs": {
                "config": None,
                "signal_model": signal_model,
                "rate_table": None,
            },
        },
        limits / "expected_limits.yaml",
    )
    return limits


def test_script_writes_rate_table_and_coupling_limits(tmp_path: Path) -> None:
    limits = _limits_dir(tmp_path)
    sigma = tmp_path / "sigma.csv"
    sigma.write_text("energy_keV,sigma_pe_b\n50,360\n1000,0.045\n")
    rates = tmp_path / "alp_rates.csv"
    script.main(
        [
            "--limits-dir",
            str(limits),
            "--model",
            "alp",
            "--write-rate-table",
            "--sigma-pe",
            str(sigma),
            "--rate-table",
            str(rates),
        ]
    )
    result = pl.read_parquet(limits / "coupling_limits_alp.parquet")
    assert {"g90_median", "g90_q975", "g90_asimov"} <= set(result.columns)
    assert (limits / "coupling_limits_alp.png").is_file()
    record = read_yaml(limits / "coupling_limits_alp.yaml")
    assert record["channels_in_fit"] == "absorption only"
    assert record["rate_table_header"][0].startswith("alp rates")


def test_script_checks_the_model(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--model"):
        script.main(["--limits-dir", str(_limits_dir(tmp_path))])
    combined = _limits_dir(tmp_path / "c", signal_model="alp")
    with pytest.raises(SystemExit, match="would not match"):
        script.main(["--limits-dir", str(combined), "--model", "dark-photon"])
    with pytest.raises(SystemExit, match="xi the fit used"):
        script.main(["--limits-dir", str(combined), "--write-rate-table"])
