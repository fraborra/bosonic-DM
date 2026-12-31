# Copyright (C) 2026 Francesco Borra
#

"""``scripts/stan_grid_comparison.py`` on minimal pipeline outputs."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from signal_pipeline_outputs import (
    OBSERVED,
    write_interaction_efficiency,
    write_signal_pipeline_outputs,
)

from bosonic_dm.config import load_analysis_config
from bosonic_dm.fitting.signal_fit import SIGNAL_SYSTEMATICS_STAN_FILE
from bosonic_dm.fitting.stan_utils import sha256_file
from bosonic_dm.pipeline.background import background_fit_dir
from bosonic_dm.pipeline.sensitivity import (
    MaskedLines,
    exclude_masked_masses,
    load_masked_lines,
)
from bosonic_dm.yaml_io import read_yaml, write_yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stan_grid_comparison.py"
_spec = importlib.util.spec_from_file_location("stan_grid_comparison", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

SAMPLER = ["--chains", "4", "--iter-warmup", "300", "--iter-sampling", "800"]


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    write_signal_pipeline_outputs(tmp_path)
    return tmp_path / "config.yaml"


def _run(config_path: Path, outdir: Path, signal_model: Any, *extra: str) -> None:
    script.main(
        [
            "--config",
            str(config_path),
            "--outdir",
            str(outdir),
            "--masses",
            "290,310",
            "--n-toys",
            "3",
            "--stan-exe",
            str(signal_model.exe_file),
            *SAMPLER,
            *extra,
        ]
    )


def test_main_writes_all_outputs(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    for name in (
        "stan_per_toy.parquet",
        "comparison.parquet",
        "comparison.png",
        "comparison.yaml",
        "per_mass/290keV_t0-2.parquet",
        "per_mass/310keV_t0-2.parquet",
    ):
        assert (outdir / name).is_file(), name
    record = read_yaml(outdir / "comparison.yaml")
    assert record["complete"] is True
    assert record["masses_present"] == [290.0, 310.0]
    assert record["masses_requested"] == [290.0, 310.0]
    assert record["masses_incomplete"] == []
    assert record["settings"]["n_toys"] == 3
    assert "passed_all" in record["agreement"]


def test_second_run_skips_the_fits(
    config_path: Path,
    tmp_path: Path,
    signal_model: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    _no_fits(monkeypatch)
    _run(config_path, outdir, signal_model)


def _no_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_a: Any, **_k: Any) -> None:
        msg = "stan_limits must not be called"
        raise AssertionError(msg)

    monkeypatch.setattr(script, "stan_limits", fail)


def test_adding_toys_later_matches_one_run(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    single = tmp_path / "single"
    _run(config_path, single, signal_model, "--n-toys", "5")
    added = tmp_path / "added"
    _run(config_path, added, signal_model, "--n-toys", "5", "--toys", "0:3")
    partial = read_yaml(added / "comparison.yaml")
    assert partial["complete"] is False
    assert partial["masses_incomplete"] == [290.0, 310.0]

    _run(config_path, added, signal_model, "--n-toys", "5", "--toys", "3:5")
    assert (added / "per_mass" / "290keV_t3-4.parquet").is_file()
    assert read_yaml(added / "comparison.yaml")["complete"] is True
    a = pl.read_parquet(single / "stan_per_toy.parquet")
    b = pl.read_parquet(added / "stan_per_toy.parquet")
    assert a.equals(b)

    # a smaller --n-toys compares only the first toys
    with pytest.raises(SystemExit, match="need --signal-model"):
        _run(config_path, added, signal_model, "--compare-only")
    assert pl.read_parquet(added / "stan_per_toy.parquet")["toy"].max() == 2


def test_old_one_file_per_mass_is_read(
    config_path: Path,
    tmp_path: Path,
    signal_model: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    per_mass = outdir / "per_mass"
    for mass in ("290", "310"):
        (per_mass / f"{mass}keV_t0-2.parquet").rename(per_mass / f"{mass}keV.parquet")
    _no_fits(monkeypatch)
    _run(config_path, outdir, signal_model)
    assert read_yaml(outdir / "comparison.yaml")["complete"] is True


def test_overwrite_refits_only_the_requested_toys(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    before = pl.read_parquet(outdir / "stan_per_toy.parquet")
    _run(config_path, outdir, signal_model, "--overwrite", "--toys", "1:3")
    per_mass = outdir / "per_mass"
    assert pl.read_parquet(per_mass / "290keV_t0-2.parquet")["toy"].to_list() == [0]
    assert pl.read_parquet(per_mass / "290keV_t1-2.parquet")["toy"].to_list() == [1, 2]
    after = pl.read_parquet(outdir / "stan_per_toy.parquet")
    # same seeds: the refit gives the same limits
    assert before.equals(after)
    assert read_yaml(outdir / "comparison.yaml")["complete"] is True


def test_toys_saved_twice_are_rejected(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    per_mass = outdir / "per_mass"
    pl.read_parquet(per_mass / "290keV_t0-2.parquet").head(1).write_parquet(
        per_mass / "290keV_t0-0.parquet"
    )
    with pytest.raises(SystemExit, match="more than once"):
        _run(config_path, outdir, signal_model, "--compare-only")


def test_parse_toy_range() -> None:
    assert script.parse_toy_range("200:1000") == (200, 1000)
    for bad in ("5", "3:3", "-1:2", "a:b"):
        with pytest.raises(argparse.ArgumentTypeError):
            script.parse_toy_range(bad)


def test_toy_range_beyond_n_toys_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            ["--config", "c.yaml", "--outdir", str(tmp_path), "--toys", "0:300"]
        )
    args = script.parse_args(["--config", "c.yaml", "--outdir", str(tmp_path)])
    assert args.toys == (0, 200)


def test_split_jobs_then_compare_only_match_one_job(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    single = tmp_path / "single"
    split = tmp_path / "split"
    _run(config_path, single, signal_model)
    for index in ("0", "1"):
        _run(config_path, split, signal_model, "--n-jobs", "2", "--job-index", index)
    # One interaction only: compared, but refused as the standard limits.
    with pytest.raises(SystemExit, match="need --signal-model"):
        _run(config_path, split, signal_model, "--compare-only")
    assert not (split / "expected_limits.parquet").exists()
    a = pl.read_parquet(single / "comparison.parquet")
    b = pl.read_parquet(split / "comparison.parquet")
    assert a.equals(b)
    assert read_yaml(split / "comparison.yaml")["complete"] is True


def test_tampered_grid_table_is_rejected(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    from bosonic_dm.config import load_analysis_config  # noqa: PLC0415
    from bosonic_dm.fitting.sensitivity import expected_limits  # noqa: PLC0415
    from bosonic_dm.pipeline.sensitivity import load_signal_inputs  # noqa: PLC0415

    inputs = load_signal_inputs(load_analysis_config(config_path))
    grid = expected_limits(
        [290.0, 310.0],
        inputs.backgrounds,
        n_toys=3,
        base_seed=20261117,
        n_bootstrap=0,
        **inputs.window_options,
    ).per_toy
    good = tmp_path / "good.parquet"
    grid.write_parquet(good)
    _run(config_path, tmp_path / "ok", signal_model, "--grid-per-toy", str(good))

    bad = tmp_path / "bad.parquet"
    grid.with_columns(pl.col("r90") * 1.01).write_parquet(bad)
    with pytest.raises(SystemExit, match="290"):
        _run(
            config_path, tmp_path / "bad_out", signal_model, "--grid-per-toy", str(bad)
        )


def test_stan_sees_the_toys_not_the_data(
    config_path: Path,
    tmp_path: Path,
    signal_model: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[np.ndarray] = []
    real = script.stan_limits

    def spy(window: Any, counts: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen.append(np.array(counts))
        assert counts.shape[0] == 3
        assert not np.all(counts == OBSERVED)
        return real(window, counts, *args, **kwargs)

    monkeypatch.setattr(script, "stan_limits", spy)
    _run(config_path, tmp_path / "out", signal_model)

    from bosonic_dm.config import load_analysis_config  # noqa: PLC0415
    from bosonic_dm.fitting.sensitivity import (  # noqa: PLC0415
        draw_background_toys,
        stack_backgrounds,
    )
    from bosonic_dm.pipeline.sensitivity import load_signal_inputs  # noqa: PLC0415

    inputs = load_signal_inputs(load_analysis_config(config_path))
    _, b_hat = stack_backgrounds(inputs.backgrounds)
    toys = draw_background_toys(b_hat, 3, 20261117)
    assert len(seen) == 2
    for counts in seen:
        width = counts.shape[2]
        # the window is a contiguous slice of the full-spectrum toys
        starts = [
            i
            for i in range(toys.shape[2] - width + 1)
            if np.array_equal(toys[:, :, i : i + width], counts)
        ]
        assert starts


def test_split_masses_is_interleaved_disjoint_and_covering() -> None:
    masses = np.arange(10.0)
    parts = [script.split_masses(masses, 3, i) for i in range(3)]
    np.testing.assert_array_equal(parts[0], [0, 3, 6, 9])
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), masses)
    assert len(set(np.concatenate(parts))) == masses.size


@pytest.mark.parametrize("index", [-1, 3])
def test_split_masses_rejects_bad_index(index: int) -> None:
    with pytest.raises(ValueError, match="job"):
        script.split_masses(np.arange(5.0), 3, index)


def test_job_split_defaults_from_slurm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "SLURM_ARRAY_TASK_COUNT",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_ARRAY_TASK_MIN",
    ):
        monkeypatch.delenv(key, raising=False)
    assert script.parse_args(["--config", "c", "--outdir", "o"]).n_jobs == 1
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "4")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "12")
    monkeypatch.setenv("SLURM_ARRAY_TASK_MIN", "10")
    args = script.parse_args(["--config", "c", "--outdir", "o"])
    assert (args.n_jobs, args.job_index) == (4, 2)


def test_mass_presets() -> None:
    coarse = script.parse_mass_option("coarse")
    fine = script.parse_mass_option("fine")
    assert len(coarse) == 37
    assert len(fine) == 313
    assert set(coarse) <= set(fine)
    assert np.array_equal(script.parse_mass_option("300,500"), np.array([300.0, 500.0]))


V7_LINES = MaskedLines((238.632, 295.224, 338.32, 351.932, 911.204, 968.971), 5.0)


def test_standard_masses_skip_the_masked_lines() -> None:
    masses = exclude_masked_masses(script.parse_mass_option("standard"), V7_LINES)
    assert masses.size == 421
    assert (masses[0], masses[-1]) == (123.0, 1022.0)
    kept = set(masses.tolist())
    assert {289.0, 301.0, 345.0} <= kept
    assert not {235.0, 239.0, 243.0, 291.0, 299.0, 911.0, 969.0} & kept
    # Inclusive edges; a mass outside +-5 keV stays even if its bin is masked.
    lines = MaskedLines((300.0,), 5.0)
    assert lines.contains([294.9, 295.0, 305.0, 305.1]).tolist() == [
        False,
        True,
        True,
        False,
    ]
    assert not V7_LINES.contains([290.0])[0]
    assert not MaskedLines((), 5.0).contains([290.0])[0]


def test_masked_lines_must_be_recorded_and_agree(tmp_path: Path) -> None:
    def fit_dir(name: str, provenance: dict) -> Path:
        (tmp_path / name).mkdir()
        write_yaml({"provenance": provenance}, tmp_path / name / "summary.yaml")
        return tmp_path / name

    a = fit_dir("a", {"peaks_keV": [351.9, 295.2], "exclusion_width_keV": 5.0})
    b = fit_dir("b", {"peaks_keV": [295.2, 351.9], "exclusion_width_keV": 5.0})
    c = fit_dir("c", {"peaks_keV": [295.2], "exclusion_width_keV": 5.0})
    d = fit_dir("d", {})
    assert load_masked_lines({"a": a, "b": b}) == MaskedLines((295.2, 351.9), 5.0)
    with pytest.raises(ValueError, match="same gamma lines"):
        load_masked_lines({"a": a, "c": c})
    with pytest.raises(ValueError, match="does not record"):
        load_masked_lines({"d": d})


def _write_rates(config_path: Path, rate_compton: float) -> Path:
    config = load_analysis_config(config_path)
    write_interaction_efficiency(config, "dark-compton", 0.25)
    path = config.paths.inputs_root / "theory" / "alp_rates.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "mass_keV,rate_abs,rate_compton\n"
        f"100,1e19,{rate_compton}\n500,1e19,{rate_compton}\n",
        encoding="utf-8",
    )
    return path


def _mask_line(config_path: Path, peak: float) -> None:
    path = background_fit_dir(load_analysis_config(config_path), "B") / "summary.yaml"
    summary = read_yaml(path)
    summary["provenance"]["peaks_keV"] = [peak]
    write_yaml(summary, path)


def test_masses_at_masked_lines_are_never_fitted(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    _mask_line(config_path, 311.0)
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    names = [p.name for p in (outdir / "per_mass").iterdir()]
    assert names == ["290keV_t0-2.parquet"]
    record = read_yaml(outdir / "comparison.yaml")
    assert record["complete"] is True
    assert record["masses_requested"] == [290.0]
    assert record["masked_lines"] == {"peaks_keV": [311.0], "half_width_keV": 5.0}


def test_compare_only_writes_the_standard_limits(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    _write_rates(config_path, 2e19)
    outdir = tmp_path / "out"
    combined = ("--signal-model", "alp")
    _run(config_path, outdir, signal_model, *combined, "--toys", "0:2")
    # Fit jobs never write the standard table; an incomplete one is refused.
    with pytest.raises(SystemExit, match="1 of 3 toys missing"):
        _run(config_path, outdir, signal_model, *combined, "--compare-only")
    assert not (outdir / "expected_limits.parquet").exists()

    _run(config_path, outdir, signal_model, *combined)
    assert not (outdir / "expected_limits.parquet").exists()
    with pytest.raises(SystemExit, match="missing masses"):
        _run(
            config_path,
            outdir,
            signal_model,
            *combined,
            "--compare-only",
            "--masses",
            "290,300,310",
        )
    _run(config_path, outdir, signal_model, *combined, "--compare-only")
    table = pl.read_parquet(outdir / "expected_limits.parquet")
    assert table["mass_keV"].to_list() == [290.0, 310.0]
    assert table["method"].unique().to_list() == ["stan"]
    record = read_yaml(outdir / "expected_limits.yaml")
    assert record["method"] == "stan"
    assert record["channels_in_fit"] == "absorption + Compton-like"
    assert record["inputs"]["signal_model"] == "alp"
    assert record["n_toys"] == 3


def test_other_settings_in_the_same_outdir_are_rejected(
    config_path: Path, tmp_path: Path, signal_model: Any
) -> None:
    rates = _write_rates(config_path, 2e19)
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model, "--signal-model", "alp")
    with pytest.raises(SystemExit, match=r"interaction.*signal_model"):
        _run(config_path, outdir, signal_model, "--compare-only")
    with pytest.raises(SystemExit, match="sampler"):
        _run(
            config_path,
            outdir,
            signal_model,
            "--signal-model",
            "alp",
            "--adapt-delta",
            "0.9",
        )
    rates.write_text(rates.read_text().replace("2e+19", "3e+19"))
    with pytest.raises(SystemExit, match="sha256"):
        _run(config_path, outdir, signal_model, "--signal-model", "alp")


def test_zero_compton_rate_stops_before_the_fits(
    config_path: Path,
    tmp_path: Path,
    signal_model: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_rates(config_path, 0.0)
    _no_fits(monkeypatch)
    with pytest.raises(SystemExit, match="rate_compton is zero"):
        _run(config_path, tmp_path / "out", signal_model, "--signal-model", "alp")


def _systematics_file(path: Path, quality_cuts: float | None) -> Path:
    write_yaml(
        {
            "schema_version": 1,
            "efficiency_relative_sd": {"volume": 0.04, "quality_cuts": quality_cuts},
            "energy_scale_sd_keV": 0.3,
            "fwhm_sd_keV": 0.1,
        },
        path,
    )
    return path


def test_marginalised_scan_and_its_standard_limits(
    config_path: Path, tmp_path: Path, systematics_model: Any
) -> None:
    _write_rates(config_path, 2e19)
    outdir = tmp_path / "syst"
    missing = _systematics_file(tmp_path / "missing.yaml", None)
    extra = ("--signal-model", "alp", "--systematics", str(missing))
    _run(config_path, outdir, systematics_model, *extra)
    settings = read_yaml(outdir / "fit_settings.yaml")
    assert settings["systematics"]["energy_scale_sd_keV"] == 0.3
    assert settings["sha256"]["stan_model"] == sha256_file(SIGNAL_SYSTEMATICS_STAN_FILE)
    # The grid column of the per-toy table is marginalised too.
    per_toy = pl.read_parquet(outdir / "stan_per_toy.parquet")
    pull = (per_toy["r90_stan"] - per_toy["r90"]) / per_toy["r90_stan_mcse"]
    assert pull.abs().max() < 5
    with pytest.raises(SystemExit, match=r"no value for .*quality_cuts"):
        _run(config_path, outdir, systematics_model, *extra, "--compare-only")

    complete = _systematics_file(tmp_path / "complete.yaml", 0.01)
    extra = ("--signal-model", "alp", "--systematics", str(complete))
    with pytest.raises(SystemExit, match="systematics"):
        _run(config_path, outdir, systematics_model, *extra)
    outdir = tmp_path / "complete"
    _run(config_path, outdir, systematics_model, *extra)
    _run(config_path, outdir, systematics_model, *extra, "--compare-only")
    record = read_yaml(outdir / "expected_limits.yaml")
    assert record["systematics"]["efficiency_relative_sd"]["quality_cuts"] == 0.01
    assert "marginalised" in record["interpretation"]


def test_nominal_fits_refuse_the_systematics(
    config_path: Path,
    tmp_path: Path,
    signal_model: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outdir = tmp_path / "out"
    _run(config_path, outdir, signal_model)
    # Settings of nominal fits have no new key: older directories stay valid.
    assert "systematics" not in read_yaml(outdir / "fit_settings.yaml")
    _no_fits(monkeypatch)
    _run(config_path, outdir, signal_model)
    values = _systematics_file(tmp_path / "values.yaml", 0.01)
    with pytest.raises(SystemExit, match=r"sha256.*systematics"):
        _run(config_path, outdir, signal_model, "--systematics", str(values))
