# Background pipeline

The background workflow reads PET-tier LH5 files one at a time and creates a
run-aware Parquet dataset for fast selection studies.

```bash
pixi run bosonic-dm background --config configs/local.yaml
```

## Input discovery

Set `background.pet_glob` to an explicit file pattern when possible:

```yaml
background:
  pet_glob: /path/to/pet/phy/*.lh5
```

If the value is empty or omitted, the workflow reads
`<reference_root>/<version>/config.json` and derives the physics PET-tier path.

## Dataset layout

The output is Hive-partitioned by period and run:

```text
<data_root>/parquet/background/
  period=pXX/
    run=rXXX/
      <PET-source-name>.parquet
```

Each run is mapped with the channel map valid at its physics start key. Only
multiplicity-one events are flattened permanently. Other selections remain
boolean columns so they can be varied from a notebook without rereading LH5:

- `passes_baseline`: good channel, no pulser or forced trigger, no offline muon,
  and an HPGe coincidence.
- `passes_default`: baseline plus the standard BB-like selection.
- `passes_without_bb_like`: baseline without BB-like, retaining the legacy
  delayed-discharge veto.
- `passes_lar`: no SiPM coincidence.
- `passes_analysis`: default selection combined with the configured LAr-veto
  behavior.
- `passes_comparison`: configured comparison profile combined with the same
  LAr-veto behavior.

## Reading the dataset

Polars can inspect all partitions lazily:

```python
from pathlib import Path

import polars as pl

dataset_root = Path("data/v1/parquet/background")
background = pl.scan_parquet(dataset_root, hive_partitioning=True)

selected = background.filter(pl.col("passes_analysis"))
cutflow = background.select(
    pl.len().alias("multiplicity_one"),
    pl.col("passes_baseline").sum().alias("baseline"),
    pl.col("passes_default").sum().alias("default"),
    pl.col("passes_lar").sum().alias("lar"),
    pl.col("passes_analysis").sum().alias("analysis"),
).collect()
```

## Detector usability

The dataset keeps events from every detector/run in the channel map, whatever
its usability. Group exposures count only detector/runs with usability `on`, so
drop the other events before comparing counts with exposure. Build a table of
usable `(period, run, detector_name)` triples and apply it:

```python
from bosonic_dm.cuts import build_usability_table, select_usable

period_runs = background.select("period", "run").unique().collect().rows()
usable = build_usability_table(context.get_channelmap_for_run, period_runs)
usable_events = select_usable(background, usable)
```

`prepare_background_spectra`, `plot_background_spectrum`, and
`plot_background_partition_summary` accept the same table through their `usable`
argument. The pipeline's own diagnostic plots do not apply it.

## Diagnostic plots

When `output.save_plots` is true, spectrum overlays for every configured energy
range and bin width, plus a partition summary, are written below:

```text
<plots_root>/background/
```

These plots compare event counts. They are not exposure-normalized fit inputs.
The comparison sample is correlated with the default sample, so the current
ratio error bars must not be interpreted as inference-ready uncertainties.

Exposure-normalized spectra for fitting come from `prepare_background_spectra`;
see [Spectral fits](fitting.md).

## Stan fit

The `fit` stage fits each detector group with the Stan background model and
`fit-plots` draws the diagnostics. Select groups with `--group` (see the
[CLI reference](cli.md)); settings live under `background.fit`
([configuration](configuration.md)).

```text
<data_root>/background_fits/<group_slug>/
<plots_root>/background_fit/<group_slug>/
```

The plot directory holds `residuals.png`, `chains.png`, `corner.png`, `ppc.png`
(Poisson deviance) and `loo_pit.png`, plus `ppc.yaml` with the goodness-of-fit
numbers: `deviance.bayesian_p_value` and, under `loo_pit`, the
`uniformity_p_value`, `method`, `n_bins`, `max_pareto_k` and
`n_pareto_k_above_0p7`, and `n_abs_z_above_3` with `expected_abs_z_above_3`
(quantile residuals beyond 3). All are drawn from the saved `posterior.nc`, so
`--stage fit-plots` on existing fits replots without refitting. A missing plot,
e.g. `loo_pit.png` for groups plotted before it existed, is drawn on the next
`fit-plots` run.

The manifest records each group's fit with its fit setup. A changed setup or a
rebuilt dataset triggers a refit; `--overwrite` forces one. On NERSC:
`sbatch scripts/run_bkg.sh <group|all> [stage ...]`.

## Reuse and rebuilding

The manifest stores the cut setup, selected PET files, written and reused
partitions, plot setup, and warnings. A cached dataset is reused when Parquet
fragments exist and the recorded cut setup matches. A changed setup or
`--overwrite` forces a rebuild. Plot compatibility is tracked separately.

The manifest is written to `<data_root>/background_manifest.yaml` when
`output.write_manifest` is enabled.
