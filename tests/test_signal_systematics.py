# Copyright (C) 2026 Francesco Borra
#

"""``scripts/signal_systematics.py`` against the closed form and on minimal outputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from signal_pipeline_outputs import write_signal_pipeline_outputs

from bosonic_dm.fitting.signal_template import (
    build_signal_window,
    gaussian_bin_probabilities,
)
from bosonic_dm.pipeline.sensitivity import load_signal_inputs
from bosonic_dm.yaml_io import read_yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "signal_systematics.py"
_spec = importlib.util.spec_from_file_location("signal_systematics", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

EDGES = np.linspace(-15.0, 15.0, 3001)
B_HAT = np.full(EDGES.size - 1, 7.0)
USED = np.ones(EDGES.size - 1, dtype=bool)


def _peak(centre: float, sigma: float) -> np.ndarray:
    return gaussian_bin_probabilities(EDGES, centre, sigma)


@pytest.mark.parametrize("shift", [0.0, 0.3, -0.3])
def test_displaced_peak_matches_the_closed_form(shift: float) -> None:
    sigma = 0.6
    change = script.limit_change(_peak(0, sigma), _peak(shift, sigma), B_HAT, USED)
    assert change == pytest.approx(np.expm1(shift**2 / (4 * sigma**2)), abs=1e-4)


def test_wider_peak_matches_the_closed_form() -> None:
    nominal, true = 0.6, 0.7
    change = script.limit_change(_peak(0, nominal), _peak(0, true), B_HAT, USED)
    expected = np.sqrt((nominal**2 + true**2) / (2 * nominal**2)) - 1
    assert change == pytest.approx(expected, abs=1e-4)


def test_masked_bins_are_ignored() -> None:
    used = USED.copy()
    used[: used.size // 2] = False
    b_hat = np.where(used, 7.0, np.nan)
    change = script.limit_change(_peak(0, 0.6), _peak(0, 0.6), b_hat, used)
    assert change == pytest.approx(0.0)


def test_unvaried_template_is_the_nominal_one(tmp_path: Path) -> None:
    inputs = load_signal_inputs(write_signal_pipeline_outputs(tmp_path))
    window = build_signal_window(300.0, inputs.backgrounds, **inputs.window_options)
    np.testing.assert_allclose(
        script.varied_template(window), window.stacked("signal_template")
    )


def test_main_writes_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_signal_pipeline_outputs(tmp_path)
    monkeypatch.setattr(script, "load_analysis_config", lambda _: config)
    output = tmp_path / "systematics" / "signal.yaml"
    script.main(
        [
            "--config",
            "unused.yaml",
            "--signal-model",
            "absorption",
            "--masses",
            "300",
            "--output",
            str(output),
        ]
    )
    row = read_yaml(output)["change_percent"]["absorption"]["300"]
    assert row["scale_up"] == pytest.approx(row["scale_down"], rel=0.05)
    assert row["scale_up"] > 0
    assert row["fwhm_up"] > 0 > row["fwhm_down"]
    assert "energy scale:" in capsys.readouterr().out
