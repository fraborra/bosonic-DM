# Copyright (C) 2026 Francesco Borra
#

"""``scripts/check_background_fits.py`` and the thesis figures on a toy fit."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl
import pytest
from dbetto import Props
from signal_pipeline_outputs import write_signal_pipeline_outputs as write_outputs

from bosonic_dm.config import AnalysisConfig
from bosonic_dm.cuts import compute_group_exposure
from bosonic_dm.fitting.background_fit import BackgroundFitSummary
from bosonic_dm.pipeline.background import background_fit_dir, load_background_groups
from bosonic_dm.pipeline.manifest import current_background_fit_setup
from bosonic_dm.yaml_io import read_yaml, write_yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script("check_background_fits")
figures = _load_script("thesis_background_figures")


@pytest.fixture
def config(tmp_path: Path, saved_toy_fits: dict) -> AnalysisConfig:
    """Pipeline outputs whose group B holds a real toy fit with provenance."""
    config = write_outputs(tmp_path)
    fit_dir = background_fit_dir(config, "B")
    shutil.copytree(saved_toy_fits["no_linear"], fit_dir, dirs_exist_ok=True)
    _edit_summary(
        fit_dir,
        passed_diagnostics=True,
        provenance={
            "group": "B",
            "exposure_kg_yr": _exposure(config),
            "fit_setup": current_background_fit_setup(config),
            "peaks_keV": [583.187],
            "exclusion_width_keV": 10.0,  # the toy bins are 20 keV wide
        },
    )
    return config


def _exposure(config: AnalysisConfig) -> float:
    return compute_group_exposure(_eres(config), load_background_groups(config)["B"])


def _eres(config: AnalysisConfig) -> Any:
    path = config.paths.inputs_root / "dictionaries" / "eres_dict.yaml"
    return Props.read_from(str(path))


def _edit_summary(fit_dir: Path, **changes: Any) -> None:
    record = read_yaml(fit_dir / "summary.yaml")
    write_yaml({**record, **changes}, fit_dir / "summary.yaml")


def _check(config: AnalysisConfig) -> dict[str, Any]:
    groups = load_background_groups(config)
    return script.check_group(config, "B", groups["B"], _eres(config))


def test_good_fit_has_no_failure(config: AnalysisConfig) -> None:
    record = _check(config)
    status = record["status"]
    assert {status[k] for k in ("grouping", "settings", "sampler")} == {"ok"}
    assert status["files"] == "WARN"  # fit-plots has not run
    assert script.overall_status(record) != "FAIL"
    assert 0 <= record["goodness_of_fit"]["deviance_bayesian_p_value"] <= 1
    masked = {r["line_keV"] for r in record["lines"] if r["masked"]}
    assert masked == {583.187}
    assert "c0" not in record["parameters"]  # fixed in the no_linear model
    assert "N_2nu" in script.format_group("B", record)


def test_other_grouping_fails(config: AnalysisConfig) -> None:
    fit_dir = background_fit_dir(config, "B")
    provenance = read_yaml(fit_dir / "summary.yaml")["provenance"]
    provenance["exposure_kg_yr"] *= 1.014
    _edit_summary(fit_dir, provenance=provenance)
    assert _check(config)["status"]["grouping"] == "FAIL"


def test_failed_sampler_fails(config: AnalysisConfig) -> None:
    _edit_summary(background_fit_dir(config, "B"), passed_diagnostics=False)
    assert _check(config)["status"]["sampler"] == "FAIL"


def test_changed_settings_are_named(config: AnalysisConfig) -> None:
    fit_dir = background_fit_dir(config, "B")
    provenance = read_yaml(fit_dir / "summary.yaml")["provenance"]
    provenance["fit_setup"]["peak_exclusion_width_keV"] = 12.0
    provenance["fit_setup"]["prefit_dictionary"] = "elsewhere.yaml"
    _edit_summary(fit_dir, provenance=provenance)
    record = _check(config)
    assert record["status"]["settings"] == "WARN"
    assert record["settings_differ"] == ["peak_exclusion_width_keV"]


def test_missing_fit_is_reported(config: AnalysisConfig) -> None:
    shutil.rmtree(background_fit_dir(config, "B"))
    record = _check(config)
    assert script.overall_status(record) == "FAIL"
    assert "no fit" in script.format_group("B", record)
    assert "FAIL" in script.format_overview({"B": record})


def test_line_significances_find_only_the_line() -> None:
    edges = np.arange(500.0, 701.0)
    b_hat = np.full(200, 100.0)
    counts = b_hat.astype(int).copy()
    counts[83] += 200
    summary = BackgroundFitSummary(
        parameters={},
        diagnostics={},
        passed=True,
        bin_edges=edges,
        used_in_fit=np.ones(200, dtype=bool),
        b_hat=b_hat,
        component_medians={},
        expected_counts_draws=np.tile(b_hat, (10, 1)),
        counts=counts,
    )
    rows = script.line_significances(summary, [583.187, 609.312, 911.2], 5.0)
    assert [r["line_keV"] for r in rows] == [583.187, 609.312]  # 911 is outside
    assert rows[0]["significance"] == pytest.approx(200 / np.sqrt(1000))
    assert rows[1]["significance"] == 0
    assert not rows[0]["masked"]


def test_compare_uses_background_per_exposure(tmp_path: Path) -> None:
    for name, exposure in (("new", 6.0), ("old", 8.0)):
        (tmp_path / name).mkdir()
        write_yaml(
            {"provenance": {"exposure_kg_yr": exposure}},
            tmp_path / name / "summary.yaml",
        )
        pl.DataFrame(
            {
                "bin_lo_keV": [150.0, 700.0],
                "bin_hi_keV": [151.0, 701.0],
                "B_hat": [exposure * 2, exposure * 3],
            }
        ).write_parquet(tmp_path / name / "bhat.parquet")
    ratio = script.compare_fits(tmp_path / "new", tmp_path / "old")
    assert ratio["exposure"] == pytest.approx(0.75)
    assert ratio["110-200 keV"] == pytest.approx(1.0)
    assert ratio["565-1100 keV"] == pytest.approx(1.0)
    assert script.compare_fits(tmp_path / "new", tmp_path / "none") is None


def test_main_writes_yaml_for_another_data_root(
    config: AnalysisConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    moved = tmp_path / "v7"
    shutil.move(config.paths.data_root, moved)
    output = tmp_path / "check.yaml"
    args = ["--config", str(tmp_path / "config.yaml"), "--data-root", str(moved)]
    args += ["--compare-root", str(moved), "--groups", "B", "--output", str(output)]
    assert script.main(args) == 0
    assert "total" in capsys.readouterr().out
    record = read_yaml(output)["B"]
    assert record["compare"]["exposure"] == 1.0


def test_thesis_figures_are_written(config: AnalysisConfig, tmp_path: Path) -> None:
    paths = figures.draw_group(config, "B", tmp_path / "ch4")
    names = [f"{name}-B.pdf" for name in ("bkgfit", "ppc", "loo-pit", "corner")]
    assert [p.name for p in paths] == names
    assert all(p.stat().st_size > 0 for p in paths)
