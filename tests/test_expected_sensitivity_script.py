# Copyright (C) 2026 Francesco Borra
#

"""``scripts/expected_sensitivity.py`` and ``load_signal_inputs`` on minimal outputs."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from signal_pipeline_outputs import (
    B_HAT,
    FIT_EDGES_KEV,
    OBSERVED,
    write_interaction_efficiency,
    write_signal_pipeline_outputs,
)

from bosonic_dm.config import AnalysisConfig
from bosonic_dm.fitting.sensitivity import draw_background_toys
from bosonic_dm.fitting.signal_template import SignalWindow
from bosonic_dm.pipeline.background import background_fit_dir
from bosonic_dm.pipeline.sensitivity import load_signal_inputs
from bosonic_dm.yaml_io import read_yaml, write_yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "expected_sensitivity.py"
_spec = importlib.util.spec_from_file_location("expected_sensitivity", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

SEED = 7


@pytest.fixture
def config(tmp_path: Path) -> AnalysisConfig:
    return write_signal_pipeline_outputs(tmp_path)


def test_load_signal_inputs_reads_the_pipeline_outputs(config: AnalysisConfig) -> None:
    inputs = load_signal_inputs(config)
    assert list(inputs.backgrounds) == ["B"]
    assert inputs.fit_dirs == {"B": background_fit_dir(config, "B")}
    assert inputs.efficiency_tables[0].is_file()
    np.testing.assert_allclose(inputs.backgrounds["B"].b_hat, B_HAT)
    assert set(inputs.window_options) == {
        "eres_dict",
        "groups_dict",
        "group_efficiencies",
    }


def test_load_signal_inputs_extends_the_efficiency(config: AnalysisConfig) -> None:
    last = load_signal_inputs(config).group_efficiencies["B"]
    extended = load_signal_inputs(
        replace(config, efficiency_extrapolate_to_keV=last.energies_keV[-1] + 2.0)
    )
    efficiency = extended.group_efficiencies["B"]
    assert efficiency.energies_keV[-1] == pytest.approx(last.energies_keV[-1] + 2.0)
    assert efficiency.efficiency[-1] == pytest.approx(last.efficiency[-1])
    assert extended.provenance["efficiency_extrapolate_to_keV"] == pytest.approx(
        last.energies_keV[-1] + 2.0
    )


def test_load_signal_inputs_rejects_unknown_groups(config: AnalysisConfig) -> None:
    with pytest.raises(ValueError, match="Groups not in"):
        load_signal_inputs(config, groups=["C"])


def _run(tmp_path: Path, *extra: str) -> Path:
    outdir = tmp_path / "sensitivity"
    script.main(
        [
            "--config",
            str(tmp_path / "config.yaml"),
            "--masses",
            "290,300,310",
            "--n-toys",
            "5",
            "--seed",
            str(SEED),
            "--outdir",
            str(outdir),
            *extra,
        ]
    )
    return outdir


def test_main_writes_outputs_and_records_the_config(
    config: AnalysisConfig, tmp_path: Path
) -> None:
    outdir = _run(tmp_path, "--window-plot-masses", "300")
    for name in (
        "limits_per_toy.parquet",
        "expected_limits.parquet",
        "expected_limits.yaml",
        "expected_limits.png",
        "window_300keV.png",
    ):
        assert (outdir / name).is_file(), name
    record = read_yaml(outdir / "expected_limits.yaml")
    assert record["inputs"]["config"] == str(tmp_path / "config.yaml")
    assert record["inputs"]["interaction"] == "axio-electric"
    assert record["inputs"]["background_fit_dirs"] == {
        "B": str(background_fit_dir(config, "B"))
    }
    assert record["masses_keV"]["n"] == 3


@pytest.mark.usefixtures("config")  # writes the inputs and config.yaml
def test_window_plot_shows_toy_0_not_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plotted: list[SignalWindow] = []

    def fake_plot(window: SignalWindow, _rate: float, **kwargs: Any) -> Any:
        plotted.append(window)
        assert kwargs["counts_label"] == "toy 0"
        assert kwargs.get("counts") is None
        return script.plt.figure()

    monkeypatch.setattr(script, "plot_window_fit", fake_plot)
    _run(tmp_path, "--window-plot-masses", "300")

    assert len(plotted) == 1
    window = plotted[0]
    full_toy = draw_background_toys(
        np.full((1, len(FIT_EDGES_KEV) - 1), B_HAT), 1, SEED
    )[0]
    lo = int(np.searchsorted(FIT_EDGES_KEV, window.bin_edges[0]))
    expected = full_toy[:, lo : lo + len(window.bin_edges) - 1]
    np.testing.assert_array_equal(window.stacked("counts"), expected)
    assert not np.all(window.stacked("counts") == OBSERVED)


def test_parse_masses_mixes_numbers_and_ranges() -> None:
    masses = script.parse_masses("1020,123,150,200:220:10,150")
    np.testing.assert_allclose(masses, [123, 150, 200, 210, 220, 1020])
    np.testing.assert_allclose(script.parse_masses("100:102:1"), [100, 101, 102])
    assert len(script.parse_masses("123,150,175,200:400:10,450:1000:50,1020")) == 37


def _write_dark_photon_inputs(config: AnalysisConfig, xi: float) -> Path:
    write_interaction_efficiency(config, "dark-compton", 0.25)
    path = config.paths.inputs_root / "theory" / "dark-photon_rates.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"mass_keV,rate_abs,rate_compton\n100,1.0,{xi}\n500,1.0,{xi}\n",
        encoding="utf-8",
    )
    return path


def test_signal_model_sums_the_efficiencies(config: AnalysisConfig) -> None:
    rate_path = _write_dark_photon_inputs(config, xi=2.0)
    inputs = load_signal_inputs(config, signal_model="dark-photon")
    eps, _, _ = inputs.group_efficiencies["B"].at(300)
    # The fixture rounds event counts, so the efficiencies are not exact.
    assert eps == pytest.approx(0.5 + 2.0 * 0.25, rel=1e-3)
    assert inputs.provenance["interaction"] is None
    assert inputs.provenance["signal_model"] == "dark-photon"
    assert inputs.provenance["rate_table"] == str(rate_path)
    assert len(inputs.provenance["efficiency_tables"]) == 2


def test_signal_model_limit_scales_with_the_efficiency(
    config: AnalysisConfig, tmp_path: Path
) -> None:
    _write_dark_photon_inputs(config, xi=2.0)
    single_dir = _run(tmp_path).rename(tmp_path / "single")
    single = pl.read_parquet(single_dir / "limits_per_toy.parquet")
    combined_dir = _run(tmp_path, "--signal-model", "dark-photon")
    combined = pl.read_parquet(combined_dir / "limits_per_toy.parquet")
    # One group: the combined efficiency is 1.0 instead of 0.5, so with the
    # same toys every limit halves.
    np.testing.assert_allclose(
        combined["r90"].to_numpy(), 0.5 * single["r90"].to_numpy(), rtol=1e-3
    )
    record = read_yaml(combined_dir / "expected_limits.yaml")
    assert record["inputs"]["signal_model"] == "dark-photon"
    assert record["inputs"]["interaction"] is None


def test_interaction_and_signal_model_are_exclusive(tmp_path: Path) -> None:
    base = ["--config", "c.yaml", "--masses", "300", "--outdir", str(tmp_path)]
    with pytest.raises(SystemExit):
        script.parse_args(
            [*base, "--interaction", "dark-compton", "--signal-model", "alp"]
        )
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--rate-table", "r.csv"])


def test_systematics_can_be_taken_one_at_a_time(
    config: AnalysisConfig, tmp_path: Path
) -> None:
    del config  # writes the pipeline outputs
    values = tmp_path / "values.yaml"
    write_yaml(
        {
            "schema_version": 1,
            "efficiency_relative_sd": {"volume": 0.04, "quality_cuts": None},
            "energy_scale_sd_keV": 0.3,
            "fwhm_sd_keV": 0.1,
        },
        values,
    )
    option = ("--systematics", str(values))
    record = read_yaml(_run(tmp_path, *option) / "expected_limits.yaml")
    assert record["systematics"]["fwhm_sd_keV"] == 0.1
    outdir = _run(tmp_path, *option, "--only-systematic", "volume")
    record = read_yaml(outdir / "expected_limits.yaml")
    assert record["systematics"] == {
        "efficiency_relative_sd": {"volume": 0.04, "quality_cuts": 0.0},
        "energy_scale_sd_keV": 0.0,
        "fwhm_sd_keV": 0.0,
    }
    with pytest.raises(SystemExit, match="no value yet"):
        _run(tmp_path, *option, "--only-systematic", "quality_cuts")
    with pytest.raises(SystemExit):
        _run(tmp_path, "--only-systematic", "volume")
