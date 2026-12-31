# Copyright (C) 2026 Francesco Borra
#

"""``scripts/gamma_line_positions.py`` on lines with a known position."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gamma_line_positions.py"
_spec = importlib.util.spec_from_file_location("gamma_line_positions", SCRIPT)
script = importlib.util.module_from_spec(_spec)
# The script defines a dataclass, which looks up its module in sys.modules.
sys.modules[_spec.name] = script
_spec.loader.exec_module(script)

LINE = 911.204
LOW = np.arange(906.0, 917.0)
#: FWHM [keV], background per bin and line counts, as in the data at 911 keV.
GROUPS = {"wide": (2.65, 40.0, 88.0), "narrow": (1.72, 58.0, 192.0)}


def _windows(shift: float, neighbour: float = 0.0) -> dict[str, script.LineWindow]:
    """Windows whose counts are the exact expectation for a line at ``shift``."""
    windows = {}
    for name, (fwhm, background, line_counts) in GROUPS.items():
        b_hat = np.full(LOW.size, background)
        sigma = fwhm * script.FWHM_TO_SIGMA
        empty = script.LineWindow(LOW, LOW + 1, b_hat, b_hat, sigma)
        counts = b_hat + line_counts * script.bin_probabilities(empty, LINE + shift)
        counts += neighbour * script.bin_probabilities(empty, LINE - 4 + shift)
        windows[name] = script.LineWindow(LOW, LOW + 1, counts, b_hat, sigma)
    return windows


@pytest.mark.parametrize("shift", [0.0, 0.25, -0.33])
def test_known_shift_is_recovered(shift: float) -> None:
    fit = script.fit_shift(_windows(shift), LINE)
    assert fit["shift_keV"] == pytest.approx(shift, abs=2e-3)
    for name, (_, _, line_counts) in GROUPS.items():
        assert fit["line_counts"][name] == pytest.approx(line_counts, rel=0.01)


def test_background_level_is_free() -> None:
    windows = {
        name: script.LineWindow(w.low, w.high, w.counts, 1.2 * w.b_hat, w.sigma)
        for name, w in _windows(-0.33).items()
    }
    fit = script.fit_shift(windows, LINE)
    assert fit["shift_keV"] == pytest.approx(-0.33, abs=2e-3)


def test_neighbour_line_is_fitted() -> None:
    windows = _windows(-0.2, neighbour=60.0)
    fit = script.fit_shift(windows, LINE, neighbours=(LINE - 4,))
    assert fit["shift_keV"] == pytest.approx(-0.2, abs=2e-3)


def test_error_is_not_below_the_statistical_limit() -> None:
    fit = script.fit_shift(_windows(0.0), LINE)
    information = sum(
        counts / (fwhm * script.FWHM_TO_SIGMA) ** 2
        for fwhm, _, counts in GROUPS.values()
    )
    assert fit["error_keV"] > 1 / np.sqrt(information)
    assert fit["error_keV"] < 0.2
