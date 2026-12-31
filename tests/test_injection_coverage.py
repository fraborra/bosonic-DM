# Copyright (C) 2026 Francesco Borra
#

"""``scripts/injection_coverage.py`` on minimal pipeline outputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from signal_pipeline_outputs import write_signal_pipeline_outputs

from bosonic_dm.yaml_io import read_yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "injection_coverage.py"
_spec = importlib.util.spec_from_file_location("injection_coverage", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def _run(tmp_path: Path, name: str, *extra: str) -> Path:
    outdir = tmp_path / name
    script.main(
        [
            "--config",
            str(tmp_path / "config.yaml"),
            "--masses",
            "300",
            "--outdir",
            str(outdir),
            *extra,
        ]
    )
    return outdir


def test_injected_rate_is_recovered_with_the_right_coverage(tmp_path: Path) -> None:
    write_signal_pipeline_outputs(tmp_path)
    outdir = _run(tmp_path, "run", "--multiples", "5", "--n-toys", "2000")
    row = pl.read_parquet(outdir / "injection_coverage.parquet").row(0, named=True)
    assert abs(row["relative_bias"]) < 0.05
    assert row["pull_sd"] == pytest.approx(1.0, abs=0.1)
    assert row["limit_coverage"] == pytest.approx(0.9, abs=0.03)
    assert row["central68_coverage"] == pytest.approx(0.68, abs=0.04)


def test_outputs_and_seed(tmp_path: Path) -> None:
    write_signal_pipeline_outputs(tmp_path)
    first = _run(tmp_path, "first", "--n-toys", "20")
    # The stream depends on mass and multiple, not on the other points run.
    second = _run(tmp_path, "second", "--n-toys", "20", "--multiples", "3")
    toys = pl.read_parquet(first / "injection_per_toy.parquet")
    assert len(toys) == 2 * 20
    np.testing.assert_array_equal(
        toys.filter(pl.col("multiple") == 3)["median"].to_numpy(),
        pl.read_parquet(second / "injection_per_toy.parquet")["median"].to_numpy(),
    )
    record = read_yaml(first / "injection_coverage.yaml")
    assert record["inputs"]["interaction"] == "axio-electric"
    assert [row["multiple"] for row in record["results"]] == [1.0, 3.0]


def test_multiples_must_be_positive(tmp_path: Path) -> None:
    base = ["--config", "c.yaml", "--masses", "300", "--outdir", str(tmp_path)]
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--multiples", "0,3"])
