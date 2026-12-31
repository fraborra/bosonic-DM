# Copyright (C) 2026 Francesco Borra
#

"""Absorption and dark Compton rates, the rate-to-coupling conversion and its script."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import constants

from bosonic_dm.constants import M_E_KEV
from bosonic_dm.fitting.signal_models import (
    RateTable,
    coupling_from_rate,
    coupling_summary,
    load_rate_table,
)
from bosonic_dm.fitting.stan_utils import sha256_file
from bosonic_dm.fitting.systematics import CutAcceptance, load_signal_systematics
from bosonic_dm.physics.rates import (
    GERDA_COMPTON_PREFACTORS,
    GERDA_PREFACTORS,
    N_E_GE,
    PhotoelectricTable,
    absorption_prefactor,
    absorption_rate,
    build_rate_table,
    compton_prefactor,
    compton_rate,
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


def test_compton_prefactors_match_the_constants_and_gerda() -> None:
    for model, exact in (("alp", 1.2730e24), ("dark-photon", 7.7827e22)):
        prefactor = compton_prefactor(model)
        assert prefactor == pytest.approx(exact, rel=1e-3)
        assert prefactor == pytest.approx(GERDA_COMPTON_PREFACTORS[model], rel=0.01)
        assert compton_prefactor(model, rho_dm_gev_cm3=0.6) == pytest.approx(
            2 * prefactor
        )


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("alp", [5.785e20, 5.943e20, 4.204e20]),
        ("dark-photon", [6.188e20, 1.239e20, 4.887e19]),
    ],
)
def test_compton_rate_reference_values(model: str, expected: list[float]) -> None:
    rate = compton_rate(model, np.array([150.0, 500.0, 1000.0]), mass_number=76.0)
    np.testing.assert_allclose(rate, expected, rtol=1e-3)


def test_compton_rate_low_mass_limits() -> None:
    mass = 1e-3
    electrons = N_E_GE / 76.0
    # Dark photon: Thomson scattering of a flux K_V / m off N_e electrons.
    thomson_b = constants.value("Thomson cross section") * 1e28
    assert compton_rate("dark-photon", mass, mass_number=76.0) == pytest.approx(
        absorption_prefactor("dark-photon") * thomson_b * electrons / mass, rel=1e-4
    )
    # ALP: f -> 4 m^2 / m_e^2.
    assert compton_rate("alp", mass, mass_number=76.0) == pytest.approx(
        compton_prefactor("alp") * 4.0 * mass / M_E_KEV**2 * electrons, rel=1e-4
    )


@pytest.mark.parametrize("model", ["alp", "dark-photon"])
def test_compton_rate_scales_with_density_and_molar_mass(model: str) -> None:
    mass = np.array([150.0, 500.0])
    rate = compton_rate(model, mass, mass_number=76.0)
    np.testing.assert_allclose(
        compton_rate(model, mass, rho_dm_gev_cm3=0.6, mass_number=76.0), 2 * rate
    )
    natural = compton_rate(model, mass, mass_number=72.63)
    np.testing.assert_allclose(natural, rate * 76.0 / 72.63)
    np.testing.assert_allclose(
        natural / absorption_rate(model, mass, 1.0, mass_number=72.63),
        rate / absorption_rate(model, mass, 1.0, mass_number=76.0),
    )


def test_compton_rate_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown signal model"):
        compton_prefactor("axion")
    with pytest.raises(ValueError, match="Unknown signal model"):
        compton_rate("axion", 100.0)
    with pytest.raises(ValueError, match="must be positive"):
        compton_rate("alp", np.array([100.0, 0.0]))
    with pytest.raises(ValueError, match="must be positive"):
        compton_rate("alp", 100.0, mass_number=0.0)
    with pytest.raises(ValueError, match="rho_DM"):
        compton_rate("alp", 100.0, rho_dm_gev_cm3=0.0)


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
    assert not caplog.records
    path = write_rate_table(
        frame, tmp_path / "theory" / "alp_rates.csv", model="alp", sigma_pe_source="x"
    )
    text = path.read_text()
    assert text.startswith("# alp rates")
    assert f"K_C = {compton_prefactor('alp'):.4e}, N_e = 32" in text
    table = load_rate_table(path)
    np.testing.assert_allclose(table.mass_keV, masses)
    np.testing.assert_allclose(table.rate_abs, frame["rate_abs"].to_numpy())
    np.testing.assert_allclose(table.rate_compton, compton_rate("alp", masses))
    assert np.all(table.xi > 0)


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


def _limits_dir(
    tmp_path: Path, signal_model: str | None = None, rate_table: Path | None = None
) -> Path:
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
                "rate_table": None if rate_table is None else str(rate_table),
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


def _write_rates(path: Path, rate_compton: float) -> Path:
    path.write_text(
        "mass_keV,rate_abs,rate_compton\n"
        f"100,1e19,{rate_compton}\n300,4e19,{rate_compton}\n"
    )
    return path


def test_script_labels_combined_limits(tmp_path: Path) -> None:
    rates = _write_rates(tmp_path / "rates.csv", 1e20)
    limits = _limits_dir(tmp_path, signal_model="alp", rate_table=rates)
    script.main(["--limits-dir", str(limits)])
    record = read_yaml(limits / "coupling_limits_alp.yaml")
    assert record["channels_in_fit"] == "absorption + Compton-like"


def test_script_rejects_combined_limits_without_compton_rate(tmp_path: Path) -> None:
    zero = _write_rates(tmp_path / "zero.csv", 0.0)
    limits = _limits_dir(tmp_path, signal_model="alp", rate_table=zero)
    with pytest.raises(SystemExit, match="rate_compton"):
        script.main(["--limits-dir", str(limits)])
    # A good table for the conversion does not change the xi the fit used.
    good = _write_rates(tmp_path / "good.csv", 1e20)
    with pytest.raises(SystemExit, match=r"zero\.csv"):
        script.main(["--limits-dir", str(limits), "--rate-table", str(good)])
    assert not list(limits.glob("coupling_limits_*"))


def test_script_accepts_zero_compton_rate_for_absorption_only(tmp_path: Path) -> None:
    zero = _write_rates(tmp_path / "zero.csv", 0.0)
    limits = _limits_dir(tmp_path)
    script.main(
        ["--limits-dir", str(limits), "--model", "alp", "--rate-table", str(zero)]
    )
    record = read_yaml(limits / "coupling_limits_alp.yaml")
    assert record["channels_in_fit"] == "absorption only"


def _stan_and_grid_dirs(
    tmp_path: Path, model: str, grid_seed: int = 1
) -> tuple[Path, Path, Path]:
    """Stan limits at 100, 200, 300 keV, grid limits 2% higher, rate table."""
    rates = _write_rates(tmp_path / "rates.csv", 1e20)
    common = {
        "credibility": 0.9,
        "n_toys": 10,
        "half_width_keV": 12.5,
        "exposure_key": "expo",
        "groups": {"B": {"files_sha256": {"bhat.parquet": "abc"}}},
        "inputs": {
            "config": None,
            "signal_model": model,
            "rate_table": str(rates),
        },
    }
    stan, grid = tmp_path / "stan", tmp_path / "grid"
    for directory in (stan, grid):
        directory.mkdir()
    summary = _summary()
    summary.drop("r90_asimov").with_columns(
        pl.lit("stan").alias("method"), pl.lit(0.02).alias("failed_fraction")
    ).write_parquet(stan / "expected_limits.parquet")
    write_yaml(
        {
            **common,
            "method": "stan",
            "base_seed": 1,
            "masked_lines": {"peaks_keV": [150.0], "half_width_keV": 5.0},
            "fit_settings": {"sha256": {"rate_table": sha256_file(rates)}},
        },
        stan / "expected_limits.yaml",
    )
    summary.with_columns(pl.col("r90_median") * 1.02).write_parquet(
        grid / "expected_limits.parquet"
    )
    write_yaml({**common, "base_seed": grid_seed}, grid / "expected_limits.yaml")
    return stan, grid, rates


@pytest.mark.parametrize("model", ["alp", "dark-photon"])
def test_script_converts_stan_limits(tmp_path: Path, model: str) -> None:
    stan, grid, rates = _stan_and_grid_dirs(tmp_path, model)
    script.main(["--limits-dir", str(stan), "--grid-limits-dir", str(grid)])
    result = pl.read_parquet(stan / f"coupling_limits_{model}.parquet")
    expected = np.sqrt(
        result["r90_median"].to_numpy()
        / (365.25 * np.array([1e19, 2.5e19, 4e19]))  # rate_abs, interpolated
    )
    np.testing.assert_allclose(result["g90_median"].to_numpy(), expected)
    # Only limits are converted, not the failed-fit columns.
    assert {c for c in result.columns if c.startswith("g90_")} == {
        f"g90_{n}" for n in ("q025", "q16", "median", "q84", "q975", "median_mcse")
    }
    record = read_yaml(stan / f"coupling_limits_{model}.yaml")
    assert record["method"] == "stan"
    assert record["channels_in_fit"] == "absorption + Compton-like"
    assert (stan / f"coupling_limits_{model}.png").is_file()

    rates.write_text(rates.read_text().replace("1e+20", "2e+20"))
    with pytest.raises(SystemExit, match="changed after the fits"):
        script.main(["--limits-dir", str(stan)])


def test_script_rejects_mismatched_grid_and_method(tmp_path: Path) -> None:
    stan, grid, _ = _stan_and_grid_dirs(tmp_path, "alp", grid_seed=2)
    with pytest.raises(SystemExit, match="base_seed"):
        script.main(["--limits-dir", str(stan), "--grid-limits-dir", str(grid)])
    with pytest.raises(SystemExit, match="needs Stan limits"):
        script.main(["--limits-dir", str(grid), "--grid-limits-dir", str(grid)])
    with pytest.raises(SystemExit, match="does not contain grid"):
        script.main(["--limits-dir", str(stan), "--grid-limits-dir", str(stan)])
    record = read_yaml(stan / "expected_limits.yaml")
    record["method"] = "grid"
    write_yaml(record, stan / "expected_limits.yaml")
    with pytest.raises(SystemExit, match="its YAML says"):
        script.main(["--limits-dir", str(stan)])


# --- cut acceptance ---------------------------------------------------------


def _values_file(path: Path, scale_sd: float = 0.3) -> Path:
    write_yaml(
        {
            "schema_version": 1,
            "efficiency_relative_sd": {"active_volume": 0.04},
            "energy_scale_sd_keV": scale_sd,
            "fwhm_sd_keV": 0.1,
            "cut_acceptance": {
                "lar_veto": 0.9,
                "quality_cuts": {"energy_keV": [100, 300], "acceptance": [0.8, 1.0]},
            },
        },
        path,
    )
    return path


def test_cut_acceptance_corrects_the_couplings_only() -> None:
    plain = coupling_summary(_summary(), _table())
    assert "cut_acceptance" not in plain.columns
    cut = coupling_summary(_summary(), _table(), CutAcceptance(0.9, 0.95))
    np.testing.assert_allclose(cut["cut_acceptance"], 0.855)
    for name in ("median", "q025", "median_mcse"):
        assert cut[f"r90_{name}"].equals(plain[f"r90_{name}"])
        np.testing.assert_allclose(
            cut[f"g90_{name}"], plain[f"g90_{name}"] / np.sqrt(0.855)
        )


def test_script_applies_the_cut_acceptance_once(tmp_path: Path) -> None:
    stan, grid, _ = _stan_and_grid_dirs(tmp_path, "alp")
    values = _values_file(tmp_path / "values.yaml")
    dirs = ["--limits-dir", str(stan), "--grid-limits-dir", str(grid)]
    script.main(dirs)
    plain = pl.read_parquet(stan / "coupling_limits_alp.parquet")
    assert read_yaml(stan / "coupling_limits_alp.yaml")["cut_acceptance"] is None
    # Converting again starts from the rate limits: the factor enters once.
    for _ in range(2):
        script.main([*dirs, "--cut-acceptance", str(values)])
    cut = pl.read_parquet(stan / "coupling_limits_alp.parquet")
    np.testing.assert_allclose(cut["cut_acceptance"], [0.72, 0.81, 0.9])
    np.testing.assert_allclose(
        cut["g90_median"],
        plain["g90_median"] / np.sqrt(cut["cut_acceptance"].to_numpy()),
    )
    assert read_yaml(stan / "coupling_limits_alp.yaml")["cut_acceptance"] == {
        "lar_veto": 0.9,
        "quality_cuts": {"energy_keV": [100.0, 300.0], "acceptance": [0.8, 1.0]},
    }

    record = read_yaml(stan / "expected_limits.yaml")
    write_yaml({**record, "cut_acceptance": {}}, stan / "expected_limits.yaml")
    with pytest.raises(SystemExit, match="already contain"):
        script.main([*dirs, "--cut-acceptance", str(values)])


def test_script_checks_the_systematics(tmp_path: Path) -> None:
    stan, grid, _ = _stan_and_grid_dirs(tmp_path, "alp")
    values = _values_file(tmp_path / "values.yaml")
    record = read_yaml(stan / "expected_limits.yaml")
    systematics = load_signal_systematics(values).record()
    write_yaml({**record, "systematics": systematics}, stan / "expected_limits.yaml")
    # Marginalised Stan limits are not compared with nominal grid ones.
    with pytest.raises(SystemExit, match="systematics"):
        script.main(["--limits-dir", str(stan), "--grid-limits-dir", str(grid)])
    script.main(["--limits-dir", str(stan), "--cut-acceptance", str(values)])
    other = _values_file(tmp_path / "other.yaml", scale_sd=0.5)
    with pytest.raises(SystemExit, match="other uncertainties"):
        script.main(["--limits-dir", str(stan), "--cut-acceptance", str(other)])
