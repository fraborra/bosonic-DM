# How the results were obtained

This page says how to obtain each result of Chapter 4 of the thesis again: which
command, which inputs, and which file holds the answer. It gives no limit
values; read them from the files named here.

- **Code version:** `v0.2.0`. The scans ran on the same code before it was
  committed; since then only the formatting changed.
- **Where:** all commands run on NERSC from the repository root with
  `configs/nersc.yaml`, unless a step says otherwise. Paths are relative to the
  repository root.
- "Not recorded" means that the exact command was not written down when it ran.

The methods are described in [Spectral fits](fitting.md).

## Settings common to all limits

| Setting         | Value                                                      |
| --------------- | ---------------------------------------------------------- |
| Dataset         | production `v2.1.5`, five detector groups                  |
| Background fit  | 110-1100 keV, 1 keV bins, no linear term, six masked lines |
| Line mask       | +-5 keV around each line of `background.fit.peaks_keV`     |
| Signal window   | 25 keV (`--half-width 12.5`)                               |
| Toys            | 1000 per mass, seed 20261117, the same in every scan       |
| Credibility     | 90 %                                                       |
| Stan sampler    | 4 chains, 1000 warm-up, 2000 samples, `adapt_delta` 0.99   |
| Systematics     | `configs/signal_systematics.yaml`                          |
| Cut acceptances | same file, applied once when converting to couplings       |
| Rate tables     | `data/inputs/theory/`, see below                           |

The fits use the rate tables `<model>_rates.csv` (W = 76 g/mol); the couplings
use `<model>_rates_W75.71.csv`. The molar mass cancels in the ratio of the
Compton to the absorption rate, the only thing the fits take from the rate
table, so the two values of W are consistent. Do not regenerate the W = 76
tables: rounding in the last digit changes the file, and the saved scans then
refuse to be read or extended.

## Final expected limits

### 1. Signal efficiencies

```bash
sbatch scripts/run_sim.sh axio-electric
sbatch scripts/run_sim.sh dark-compton
```

- Output: `<data_root>/dictionaries/<interaction>_efficiency.parquet`.
- The tables were made in `data/v5` and copied to `data/v7`. They are per
  detector and run, so they do not depend on the detector groups. The exact
  command is not recorded.

### 2. Background fits

```bash
sbatch scripts/run_bkg.sh all
PYTHONPATH=src pixi run python3 scripts/check_background_fits.py \
    --config configs/nersc.yaml
```

- Output: `data/v7/background_fits/<group>/`. `bhat.parquet` is the fixed
  background of every limit; `summary.yaml` records the settings of the fit.
- The exact command is not recorded. The settings above are those in the saved
  `summary.yaml` files.

### 3. Stan scan with the signal systematics

Compile the model once, before the job array:

```bash
PYTHONPATH=src pixi run python3 -c "from cmdstanpy import CmdStanModel; from bosonic_dm.fitting.signal_fit import SIGNAL_SYSTEMATICS_STAN_FILE as f; CmdStanModel(stan_file=str(f))"
```

Odd masses plus 1022 keV, then even masses, in separate directories:

```bash
for m in alp dark-photon; do
  sbatch --array=0-39 --time=12:00:00 scripts/submit_stan_comparison.sh \
    --config configs/nersc.yaml --signal-model $m \
    --systematics configs/signal_systematics.yaml \
    --masses standard --n-toys 1000 --adapt-delta 0.99 \
    --outdir data/v7/sensitivity/stan_${m}_syst
  sbatch --array=0-39 --time=12:00:00 scripts/submit_stan_comparison.sh \
    --config configs/nersc.yaml --signal-model $m \
    --systematics configs/signal_systematics.yaml \
    --masses 124:1020:2 --n-toys 1000 --adapt-delta 0.99 \
    --outdir data/v7/sensitivity/stan_${m}_syst_even
done
```

- About 6 hours with 40 jobs per model and per set of masses. If a job runs out
  of time, submit the same command again: saved masses are skipped.
- The original runs used `configs/nersc_scratch.yaml`, a local copy of
  `configs/nersc.yaml` that is not in git. Its purpose is to keep the temporary
  files on `$SCRATCH`, which makes the fits faster.

### 4. One scan of 840 masses

```bash
for m in alp dark-photon; do
  s=data/v7/sensitivity/stan_${m}_syst
  cmp ${s}/fit_settings.yaml ${s}_even/fit_settings.yaml || break
  mkdir -p ${s}_all/per_mass
  cp ${s}/per_mass/*.parquet ${s}_even/per_mass/*.parquet ${s}_all/per_mass/
  cp ${s}/fit_settings.yaml ${s}_all/
  PYTHONPATH=src pixi run python3 scripts/stan_grid_comparison.py \
    --compare-only --config configs/nersc.yaml --signal-model $m \
    --systematics configs/signal_systematics.yaml \
    --masses 123:1022:1 --n-toys 1000 --adapt-delta 0.99 \
    --outdir ${s}_all
done
```

- Output: `expected_limits.parquet` (limits on the rate) and `comparison.yaml`
  (Stan against the grid) in `data/v7/sensitivity/stan_<model>_syst_all/`.
- `criterion_pull_mean_per_mass` is false for both models. This was examined and
  accepted: the masses beyond the threshold are statistical fluctuations or have
  half of the peak masked.
- Masses with less than 80 % of the peak in unmasked bins are left out of the
  thesis: 828 of the 840 remain. This cut is made in the figure script, not in
  the scan.

### 5. Limits on the couplings

Run on the Mac, on the copied outputs:

```bash
for m in alp dark-photon; do
  d=_out/ch4_nersc/data/v7/sensitivity/stan_${m}_syst_all
  PYTHONPATH=src pixi run python3 scripts/coupling_limits.py \
    --limits-dir $d --config configs/nersc.yaml \
    --cut-acceptance configs/signal_systematics.yaml \
    --rate-table data/inputs/theory/${m}_rates_W75.71.csv \
    --outdir ${d}_W75.71
done
```

- Output: `stan_<model>_syst_all_W75.71/coupling_limits_<model>.parquet`.
  **These are the final limits.**
- W = 75.71 g/mol is the exposure-weighted molar mass of the detectors.
- The `_W75.71` rate tables come from `build_rate_table` and `write_rate_table`
  in `bosonic_dm.physics.rates`, with `mass_number=75.71` and masses from 100 to
  1022 keV every 1 keV. This reproduces the saved files exactly.

### 6. Figures

| Figure              | Command or script                                          |
| ------------------- | ---------------------------------------------------------- |
| `fig:bdm-coupling`  | `scripts/plot_coupling_limits.py` in the thesis repository |
| `fig:bdm-windowfit` | `scripts/thesis_window_fit.py`, below                      |

The GERDA and PandaX-4T curves are in `data/inputs/external/`; the header of
each file gives its source.

```bash
PYTHONPATH=src pixi run python3 scripts/thesis_window_fit.py \
    --data-root _out/ch4_nersc/data/v7 --signal-model alp \
    --limits-dir _out/ch4_nersc/data/v7/sensitivity/stan_alp_syst_all
```

## Scans without systematics

They are the reference for the size of the systematics and for the studies.

| Scan | Output in `data/v7/sensitivity/` | Masses                   |
| ---- | -------------------------------- | ------------------------ |
| Grid | `alp`, `dark-photon`             | 123-1022 keV, every keV  |
| Stan | `stan_alp`, `stan_dark-photon`   | odd masses plus 1022 keV |

```bash
sbatch scripts/submit_sensitivity.sh --config configs/nersc.yaml \
    --signal-model alp --n-toys 1000 --outdir data/v7/sensitivity/alp
```

The exact commands of the dark-photon grid scan and of the two Stan scans are
not recorded. The saved settings are those of the scans above, without
`--systematics`.

The effect of the systematics on the limit is known only for the odd masses:
there is no Stan scan of the even masses without systematics.

## Studies

### One systematic at a time

Thesis: `tab:bdm-syst`. Grid limits, same toys.

```bash
for m in alp dark-photon; do
  for s in active_volume quality_cuts lar_veto energy_scale fwhm; do
    sbatch --time=02:00:00 scripts/submit_sensitivity.sh \
      --config configs/nersc.yaml --signal-model $m \
      --systematics configs/signal_systematics.yaml --only-systematic $s \
      --masses 123:1021:2,1022 --outdir data/v7/sensitivity/${m}_syst_$s
  done
done
```

Read with `notebooks/sensitivity_systematics.ipynb`.

### Energy scale and resolution

A direct estimate, without fits or toys, of the effect of a displaced or wider
peak on the limit, and the position of the masked gamma lines in the data:

```bash
PYTHONPATH=src pixi run python3 scripts/signal_systematics.py \
    --config configs/nersc.yaml --output data/v7/systematics/signal.yaml
PYTHONPATH=src pixi run python3 scripts/gamma_line_positions.py \
    --config configs/nersc.yaml --output data/v7/systematics/line_positions.yaml
```

### Quality-cut acceptance

Thesis: `sec:bdm-eff-syst`, `fig:bdm-qc-acceptance`. Run
`notebooks/quality_cuts_acceptance.ipynb` on NERSC. The result is
`cut_acceptance.quality_cuts` in `configs/signal_systematics.yaml`.

### Fit window

Thesis: `sec:bdm-robustness`. A 50 keV window against the nominal 25 keV of
`data/v7/sensitivity/alp`:

```bash
sbatch scripts/submit_sensitivity.sh --config configs/nersc.yaml \
    --signal-model alp --n-toys 1000 --half-width 25 \
    --masses 150,200,400,500,800,1000 --outdir data/v7/sensitivity/alp_window50
```

### Bin width

Thesis: `sec:bdm-robustness`, `fig:bdm-binwidth`. Background fits and limits
with 0.5 and 2 keV bins, against the nominal 1 keV. The two configurations,
`configs/nersc_bin05.yaml` and `configs/nersc_bin2.yaml`, exist only on NERSC.
They differ from `configs/nersc.yaml` at least in:

| Key                                     | `bin05`         | `bin2`         |
| --------------------------------------- | --------------- | -------------- |
| `paths.data_root`                       | `data/v7_bin05` | `data/v7_bin2` |
| `background.fit.spectrum_bin_width_keV` | 0.5             | 2              |

```bash
for b in bin05 bin2; do
  pixi run bosonic-dm background --config configs/nersc_$b.yaml \
    --stage fit fit-plots
  sbatch scripts/submit_sensitivity.sh --config configs/nersc_$b.yaml \
    --signal-model alp --n-toys 1000 \
    --masses 150,151,200,201,400,401,500,501,800,801,1000,1001 \
    --outdir data/v7_$b/sensitivity/alp
done
```

The background fits need a compute node: about 5 hours for 0.5 keV bins. The
figure comes from `scripts/plot_binwidth.py` in the thesis repository.

### Injected peak absorbed by the background fit

Thesis: `sec:bdm-validation`, `tab:bdm-absorption`, `fig:bdm-absorption`.

```bash
L=data/v5/sensitivity/full/expected_limits.parquet
sbatch scripts/run_absorption.sh --limits $L
sbatch --array=0-4 scripts/run_absorption.sh --masses 150 --limits $L

PYTHONPATH=src pixi run python3 scripts/absorption_test.py compare \
    --config configs/nersc.yaml --masses 400 565 920
PYTHONPATH=src pixi run python3 scripts/absorption_test.py compare \
    --config configs/nersc.yaml --masses 150 \
    --output data/v7/absorption/absorption_test_150keV.yaml
PYTHONPATH=src pixi run python3 scripts/plot_absorption.py \
    --config configs/nersc.yaml --mass 400
```

- Output: `data/v7/absorption/absorption_test*.yaml` and
  `plots/ch4/absorption-400keV.pdf`.
- The size of the injected peak comes from an older scan, `data/v5`, with
  absorption only. Its command is not recorded.

### Linear term in the background

Thesis: `sec:bdm-bkg-selection`, `tab:bdm-modelsel`, `fig:bdm-elpd`.

```bash
sbatch scripts/run_model_comparison.sh
PYTHONPATH=src pixi run python3 scripts/model_comparison_fits.py merge \
    --config configs/nersc.yaml
```

Output: `data/v7/fits/linear_test/`. Do not use `data/v7/fits/background/`: in
that first run the priors kept the linear term at zero.

## Other numbers and figures of the chapter

| Thesis                                              | Source                                 |
| --------------------------------------------------- | -------------------------------------- |
| Sections 4.1-4.5.4, numbers                         | `notebooks/ch4_results.ipynb`          |
| Sections 4.1-4.5.4, figures                         | `notebooks/ch4_plots.ipynb`            |
| `tab:bdm-bkgfit`, `tab:bdm-gof`, `tab:bdm-modelsel` | `notebooks/ch4_numbers.ipynb`          |
| `fig:bdm-bkgfit`, `fig:bdm-gof`, corner plots       | `scripts/thesis_background_figures.py` |

The notebooks are committed without outputs and run on NERSC. They read the
simulated events of `data/v4` and, for `ch4_numbers.ipynb`, the efficiencies of
`data/v5` and the fits of `data/v7`.

## Not done yet

- Width of the priors in the background fit (`sec:bdm-bkg-priors`): the fits
  with other widths have not been run.
- Uncertainty on the fixed background in the signal fit (`sec:bdm-twostage`):
  the method is not decided. The limits do not include it.
- Coverage of the signal fit on many pseudo-experiments:
  `scripts/injection_coverage.py` exists, the study is postponed.
