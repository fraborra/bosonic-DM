# Copyright (C) 2026 Francesco Borra
#

"""``scripts/absorption_test.py`` on a minimal set of pipeline outputs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from signal_pipeline_outputs import B_HAT, FIT_EDGES_KEV, OBSERVED
from signal_pipeline_outputs import write_signal_pipeline_outputs as write_outputs

from bosonic_dm.config import AnalysisConfig
from bosonic_dm.fitting.background_fit import NO_LINEAR
from bosonic_dm.pipeline.background import background_fit_dir
from bosonic_dm.yaml_io import read_yaml, write_yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "absorption_test.py"
_spec = importlib.util.spec_from_file_location("absorption_test", SCRIPT)
script = importlib.util.module_from_spec(_spec)
# The script defines a dataclass, which looks up its module in sys.modules.
sys.modules[_spec.name] = script
_spec.loader.exec_module(script)

MASS = 300.0
RATE = 20.0
N_BINS = len(FIT_EDGES_KEV) - 1
N_DRAWS = 50
PREFIT = {
    "N_2nu": 20000.0,
    "N_ar39": 40000.0,
    "linear_parameters": [20.0, 20.0],
    "ar39_parameters": [1.2, 1.5, 1.0, 2.0, 3.0],
}


def _write_fit(
    fit_dir: Path,
    b_hat: np.ndarray,
    *,
    provenance: dict[str, Any],
    counts: np.ndarray | None = None,
    draws_sd: float = 0.0,
) -> None:
    """Write the ``save_background_fit`` files read by the script."""
    fit_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "bin_lo_keV": FIT_EDGES_KEV[:-1],
            "bin_hi_keV": FIT_EDGES_KEV[1:],
            "counts": np.full(N_BINS, OBSERVED) if counts is None else counts,
            "used_in_fit": np.ones(N_BINS, dtype=bool),
            "B_hat": b_hat,
        }
    ).write_parquet(fit_dir / "bhat.parquet")
    rng = np.random.default_rng(1)
    np.save(
        fit_dir / "expected_counts_draws.npy",
        b_hat + draws_sd * rng.standard_normal((N_DRAWS, N_BINS)),
    )
    write_yaml(
        {
            "passed_diagnostics": True,
            "diagnostics": {},
            "parameters": {},
            "fixed_parameters": dict(NO_LINEAR),
            "fixed_inputs": {
                "Q_keV": 2039.0,
                "ar39_loc_keV": 0.0,
                "ar39_scale_keV": 565.8,
            },
            "priors": {
                "log_rate_prior_mean": [10.0, 10.5, 0.0, 0.0],
                "log_rate_prior_sd": [0.5, 2.0, 1.0, 1.0],
                "log_shape_prior_mean": [0.0] * 5,
                "log_shape_prior_sd": [0.5] * 5,
            },
            "sampler": {"seed": 12345},
            "provenance": provenance,
        },
        fit_dir / "summary.yaml",
    )


@pytest.fixture
def config(tmp_path: Path) -> AnalysisConfig:
    """Signal pipeline outputs, a complete reference fit and a prefit."""
    config = write_outputs(tmp_path)
    _write_fit(
        background_fit_dir(config, "B"),
        np.full(N_BINS, B_HAT),
        provenance={"group": "B"},
        draws_sd=0.2,
    )
    prefit_path = config.background.fit.prefit_dictionary
    prefit_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml({"B": {config.background.fit.prefit_key: PREFIT}}, prefit_path)
    return config


@pytest.fixture
def injection(config: AnalysisConfig) -> Any:
    window = script.load_window(
        config, MASS, interaction="axio-electric", selection="all", half_width_keV=12.5
    )
    return script.group_injection(window, "B", RATE, "test")


def test_task_job_is_mass_major_then_null() -> None:
    masses, groups = [400.0, 565.0, 920.0], ["a", "b", "c", "d", "e"]
    jobs = [script.task_job(i, masses, groups) for i in range(20)]
    assert jobs[0] == (400.0, "a")
    assert jobs[6] == (565.0, "b")
    assert jobs[14] == (920.0, "e")
    assert jobs[15:] == [(None, g) for g in groups]
    with pytest.raises(ValueError, match="out of range"):
        script.task_job(20, masses, groups)


def test_limit_at_mass_reads_the_median(tmp_path: Path) -> None:
    path = tmp_path / "expected_limits.parquet"
    pl.DataFrame(
        {"mass_keV": [399.0, 400.0], "r90_median": [0.7, 0.641]}
    ).write_parquet(path)
    assert script.limit_at_mass(path, 400.0) == pytest.approx(0.641)
    with pytest.raises(ValueError, match="0 rows"):
        script.limit_at_mass(path, 401.0)


def test_injection_is_the_rounded_expected_signal(injection: Any) -> None:
    assert len(injection.window_edges) - 1 == 24
    np.testing.assert_array_equal(
        injection.counts, np.round(RATE * injection.signal_template)
    )
    assert injection.counts.sum() > 0
    assert injection.counts.dtype == np.int64


def test_inject_adds_counts_in_the_window_only(injection: Any) -> None:
    data = {"edges": FIT_EDGES_KEV, "counts": np.full(N_BINS, OBSERVED)}
    injected = script.inject(data, injection)
    added = injected["counts"] - data["counts"]
    sl = script.window_slice(FIT_EDGES_KEV, injection.window_edges)
    assert FIT_EDGES_KEV[sl.start] == pytest.approx(288.0)
    np.testing.assert_array_equal(added[sl], injection.counts)
    assert added.sum() == injection.counts.sum()
    assert np.all(data["counts"] == OBSERVED)  # input left untouched


def test_window_slice_rejects_misaligned_edges() -> None:
    with pytest.raises(ValueError, match="does not match"):
        script.window_slice(FIT_EDGES_KEV, np.array([288.5, 289.5]))


class _Stop(Exception):
    pass


def test_refit_uses_the_saved_fit_with_the_injection(
    config: AnalysisConfig,
    injection: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_fit(_model: object, stan_data: dict, **kwargs: Any) -> None:
        captured.update(stan_data=stan_data, **kwargs)
        raise _Stop

    monkeypatch.setattr(script, "run_background_fit", fake_fit)
    with pytest.raises(_Stop):
        script.refit_group(
            config, "B", None, tmp_path / "out", seed=7, injection=injection
        )
    data = captured["stan_data"]
    assert data["counts"].sum() == N_BINS * OBSERVED + injection.counts.sum()
    assert data["fit_c0"] == 0
    assert data["fit_cQ"] == 0
    np.testing.assert_allclose(data["log_rate_prior_mean"], [10.0, 10.5, 0.0, 0.0])
    assert captured["seed"] == 7
    sampler = config.background.fit.sampler
    assert captured["chains"] == sampler.chains
    assert captured["iter_warmup"] == sampler.iter_warmup
    assert len(captured["inits"]) == sampler.chains
    assert all("c0_free" not in init for init in captured["inits"])


def _write_refits(config: AnalysisConfig, injection: Any, absorbed: float) -> None:
    """Injected fit absorbing ``absorbed`` of the signal, and a null fit."""
    b0 = np.full(N_BINS, B_HAT)
    sl = script.window_slice(FIT_EDGES_KEV, injection.window_edges)
    b_inj = b0.copy()
    b_inj[sl] += absorbed * injection.counts
    record = {
        "group": "B",
        "absorption_test": {
            "kind": "injected",
            "injection": script.injection_record(injection),
        },
    }
    _write_fit(script.absorption_fit_dir(config, "B", MASS), b_inj, provenance=record)
    _write_fit(
        script.absorption_fit_dir(config, "B", None),
        b0 + 0.001,
        provenance={"group": "B", "absorption_test": {"kind": "null"}},
    )


def test_compare_measures_the_absorbed_fraction(
    config: AnalysisConfig, injection: Any
) -> None:
    _write_refits(config, injection, absorbed=0.1)
    report = script.compare(config, [MASS], ["B"])
    entry = report["masses"]["300keV"]
    group, total = entry["groups"]["B"], entry["total"]
    n_injected = float(injection.counts.sum())
    assert group["injected_counts"] == pytest.approx(n_injected)
    assert total["absorbed_fraction"] == pytest.approx(0.1)
    assert total["null_fraction"] == pytest.approx(24 * 0.001 / n_injected)
    assert total["absorbed_fraction_vs_null"] == pytest.approx(
        0.1 - 24 * 0.001 / n_injected
    )
    assert group["b0_window_sum_posterior_sd"] == pytest.approx(
        0.2 * np.sqrt(24), rel=0.3
    )

    bias = entry["grid_bias"]
    assert bias["injected_rate"] == pytest.approx(RATE)
    assert bias["b0"]["rate_median"] == pytest.approx(RATE, rel=0.15)
    assert bias["b_inj"]["rate_median"] < bias["b0"]["rate_median"]
    assert bias["rate_bias"] == pytest.approx(-0.1, abs=0.05)
    assert bias["b_inj"]["asimov_r90_no_signal"] > bias["b0"]["asimov_r90_no_signal"]


def test_compare_main_writes_yaml(
    config: AnalysisConfig, injection: Any, tmp_path: Path
) -> None:
    _write_refits(config, injection, absorbed=0.0)
    output = config.paths.data_root / "report.yaml"
    script.main(
        [
            "compare",
            "--config",
            str(tmp_path / "config.yaml"),
            "--masses",
            "300",
            "--output",
            str(output),
        ]
    )
    report = read_yaml(output)
    assert report["masses"]["300keV"]["total"]["absorbed_fraction"] == pytest.approx(
        0.0
    )


def test_parse_args_needs_a_rate_or_null() -> None:
    base = ["fit", "--config", "c.yaml", "--group", "B"]
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--mass", "400"])
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--mass", "400", "--inject-factor", "3"])
    args = script.parse_args([*base, "--null"])
    assert args.null
    with pytest.raises(SystemExit):
        script.parse_args(
            ["fit", "--config", "c.yaml", "--task", "3", "--inject-factor", "3"]
        )


def test_plot_absorption_draws_the_window_totals(
    config: AnalysisConfig,
    injection: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    plot = importlib.import_module("plot_absorption")
    _write_refits(config, injection, absorbed=0.1)
    window = plot.window_totals(config, ["B"], MASS)
    np.testing.assert_allclose(window.edges, injection.window_edges)
    np.testing.assert_allclose(window.injected, injection.counts)
    np.testing.assert_allclose(window.b0, B_HAT)
    np.testing.assert_allclose(window.shift, 0.1 * injection.counts, atol=1e-9)

    argv = ["--config", str(tmp_path / "config.yaml"), "--mass", "300"]
    plot.main([*argv, "--outdir", str(tmp_path)])
    assert (tmp_path / "absorption-300keV.pdf").stat().st_size > 0

    with pytest.raises(FileNotFoundError, match="No injected fit"):
        plot.window_totals(config, ["B"], MASS + 1)
