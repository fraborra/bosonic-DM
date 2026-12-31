# Spectral fits

The binned background and signal fits are Python functions under
`bosonic_dm.fitting`, sampled with [CmdStanPy](https://mc-stan.org/cmdstanpy/).
They are not exposed as `bosonic-dm` subcommands. Run them from scripts or
notebooks, for example `notebooks/bkg-stan-fit.ipynb`.

> **Status:** the background fit is being validated. The signal fit is a first
> stage: it fixes the background, so its limit does not include the background
> uncertainty. The uncertainties of the signal response enter only with
> [`--systematics`](#signal-systematics). Neither fit is ready for a published
> result.

The Stan models are in `stan/`. [`stan/README.md`](../stan/README.md) gives the
background likelihood, its parameters, and a step-by-step example with chain
checks and posterior predictive plots.

## Workflow

```text
background Parquet dataset
  └─> prepare_background_spectra  per-group histograms, exposure, fit_mask
        └─> background fit         stan/background.stan, one group at a time
              └─> B_hat            fixed per-bin background prediction
                    └─> signal fit stan/signal.stan, one mass at a time
```

## Prepare the binned spectra

`bosonic_dm.background.prepare_background_spectra` builds, for each detector
group, the analysis and comparison histograms, their exposure-normalized rates,
the group exposure, and a `fit_mask`. Bins that overlap
`[centre - exclusion_width_keV, centre + exclusion_width_keV]` around any of
`peak_centres_keV` get `fit_mask = False`. Their counts are kept, but the fits
leave them out of the likelihood. `spectrum_in_range` cuts a prepared group to a
fit window without rebinning.

The group exposure counts only detector/runs with usability `on`. The background
Parquet dataset is not filtered by usability, so pass a usability table to keep
the counts consistent with that exposure:

```python
from bosonic_dm.cuts import build_usability_table

period_runs = background.select("period", "run").unique().collect().rows()
usable = build_usability_table(context.get_channelmap_for_run, period_runs)

spectra = prepare_background_spectra(
    background,
    groups_dict,
    eres_dict,
    peak_centres_keV=peak_centres,
    usable=usable,
)
```

`build_usability_table` keeps geds that are processable and have usability `on`
in each run. `usability_table_from_eres` builds the same table from an exposure
dictionary, but cannot check `processable`. `run_background_fit` logs a reminder
of this requirement on every call.

## Background fit

`stan/background.stan` fits one group's raw counts with a 2νββ Primakoff–Rosen
shape, a linear continuum, and a modified-beta Ar39 shape. The helper functions
in `bosonic_dm.fitting.background_fit` are used in this order:

| Function                                      | Purpose                                                                                    |
| --------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `priors_from_prefit`                          | Lognormal priors centred on a `curve_fit` prefit (`fit_ar` entry).                         |
| `inits_from_prefit`                           | Per-chain initial values near the prefit, with multiplicative jitter.                      |
| `build_stan_data`                             | Stan data from a prepared spectrum; `fit_mask` becomes `use_bin`. `fixed` fixes `c0`/`cQ`. |
| `run_background_fit`                          | Sample with CmdStan (4 chains, 1000 warmup and 1000 sampling by default).                  |
| `summarize_background_fit`                    | Parameter summaries, sampler diagnostics, and the frozen `B_hat`.                          |
| `save_background_fit` / `load_background_fit` | Write and read the fit products below.                                                     |

The linear coefficients can be fixed for a run with
`build_stan_data(..., fixed={"c0": 0.0, "cQ": 0.0})` (`NO_LINEAR`), which gives
the model without the linear continuum from the same compiled Stan model. A
fixed parameter is removed from the sampled space and has no prior, as in BAT;
`stan/README.md` describes the mechanism and how to make other parameters
fixable.

Sampler checks are shared with the signal fit through
`bosonic_dm.fitting.diagnostics`. A fit passes when it has no divergences, fewer
than 5% of its post-warmup draws hit the maximum tree depth (12 in the
background fit), E-BFMI is at least 0.3, R-hat is below 1.01, and bulk and tail
effective sample sizes are at least 400. A fit with a non-finite E-BFMI, R-hat,
or effective sample size fails. Check the summary's diagnostics before using
`B_hat`.

`bosonic_dm.plotting.background_fit` plots normalized residuals with the
excluded peak windows, trace plots, and corner plots. The residual plot also
shows the 95% posterior predictive band of the counts, built from Stan's
replicated counts `counts_rep`.

Two goodness-of-fit checks use the saved posterior; the rank and trace plots
check the sampler, these check the model. Both run on the fitted bins only.

- **Posterior predictive check** (`posterior_predictive_checks`,
  `plot_background_ppc`). The test statistic is the Poisson deviance
  `D = 2 sum [n ln(n / mu) - (n - mu)]`, computed for each draw on the data and
  on that draw's `counts_rep`. The **Bayesian p-value** is
  `P(D(y_rep) >= D(y))`; values near 0 or 1 flag a misfit. It is a global check
  and tends to be conservative, because the posterior has already seen the data.
- **LOO-PIT** (`loo_pit_check`, `plot_background_loo_pit`). For each bin, the
  randomized PIT of the observed count under the leave-one-out predictive
  distribution, i.e. the posterior mixture of `Poisson(mu_s)` reweighted with
  that bin's PSIS weights. The Poisson CDF of each draw is used directly, not
  counts of replicated draws: with 4000 draws a bin with PIT below 1/4000 would
  get exactly 0, and the uniformity test would then return p ~ 1e-10 even for a
  correct model. PIT values are uniform for a calibrated model; ArviZ's
  `uniformity_test` (`pot_c`) gives a **uniformity-test p-value** (frequentist,
  not a Bayesian p-value). The plot shows the Delta-ECDF with a pointwise 95%
  band, and the LOO quantile residual `z = Phi^-1(PIT)` against energy, which is
  standard normal under the model. Local structure, such as an unmodelled line,
  shows up as adjacent bins with |z| > 3 even when both global p-values look
  fine: in a toy with an unmodelled 3-bin line both were 0.13, while the line
  bin had z = 4.6. Pareto k-hat above 0.7 marks bins whose PSIS weights are
  unreliable.

### Products

`save_background_fit` writes into the directory you pass:

| File                        | Content                                                             |
| --------------------------- | ------------------------------------------------------------------- |
| `posterior.nc`              | Full posterior as ArviZ InferenceData.                              |
| `bhat.parquet`              | Bin edges, `B_hat`, `used_in_fit`, and per-component medians.       |
| `expected_counts_draws.npy` | Thinned draws of the expected counts, shape `(draws, bins)`.        |
| `summary.yaml`              | Parameter summaries, diagnostics, sampler settings, and provenance. |

Pass `provenance` (group name, input dataset, peak list, fit window) so the
summary records how the fit was made. `summary.yaml` also records the fixed
parameters (`fixed_parameters`).

### Model comparison

`bosonic_dm.fitting.model_comparison` compares two variants of the background
fit on the same spectrum, typically the full model against `NO_LINEAR`:

| Function                             | Purpose                                                                   |
| ------------------------------------ | ------------------------------------------------------------------------- |
| `compare_background_models`          | Bayes factor from bridge-sampling estimates of both log evidences.        |
| `loo_compare_background_models`      | PSIS-LOO comparison (leave-one-bin-out) with `arviz.compare`.             |
| `background_log_marginal_likelihood` | Log evidence of one fit, after checking the NumPy density against `lp__`. |
| `bridge_sampling`                    | Generic bridge-sampling estimator for draws on an unconstrained scale.    |

The Bayes factor depends on the priors of the parameters that differ between the
variants, here the `c0`/`cQ` widths. Priors centred on a prefit of the same data
favour the larger model. See
[`stan/README.md`](../stan/README.md#compare-models) for the method, the number
of draws to use, and the checks to make before quoting a result.

## Signal fit

The signal fit uses the saved background as fixed input. For group `g` and bin
`i`:

```text
counts[g, i] ~ Poisson(B_hat[g, i] + R * S[g, i](m))
S[g, i](m) = exposure_g * efficiency_g(m) * P[g, i](m)
```

`P` is a Gaussian centred at the mass `m`. Its width is moment matched: the
squared group FWHM is the exposure-weighted mean of the detector/run FWHM², so
the Gaussian has the variance of the exposure-weighted mix of the detector/run
Gaussians. This neglects the efficiency differences between detector/runs in the
weights and the spread of their centroids. The rate `R`, in counts/(kg yr), is
shared by all groups and has a uniform prior on `[0, rate_upper]`. Bins masked
in the background fit are also masked here.

`bosonic_dm.fitting.signal_template` builds the inputs:

- `load_background_prediction` reads `B_hat` from a background fit directory.
- `group_efficiency` aggregates the run-level simulation efficiencies into
  detector groups. Pass it the efficiency table
  (`<interaction>_efficiency.parquet`, read with
  `bosonic_dm.efficiency.load_efficiency_table`). The `"all"` selection matches
  `passes_analysis` in the background data.
- `group_fwhm` returns the moment-matched FWHM and, as its uncertainty, the
  uncertainty of the exposure-weighted mean FWHM. `group_centroid_offset` gives
  an optional calibration offset per group.
- `build_signal_window` cuts the fit window (default half-width 12.5 keV, 24
  bins of 1 keV) and builds each group's template. If the background spectra
  were prepared with a non-default `exposure_key`, pass the same key here so the
  group exposure and the resolution weights use the same field.

`bosonic_dm.fitting.signal_fit` then runs the fit:

- `suggest_rate_upper` and `build_signal_stan_data` set the prior bound and the
  Stan data.
- `run_signal_fit` samples `stan/signal.stan` (1000 warmup and 2000 sampling
  iterations by default).
- `summarize_signal_fit` reports the rate posterior and the credible upper
  limit, by default at 90%. The fit fails its checks if the limit exceeds half
  the prior bound.
- `save_signal_fit` writes `rate_draws.npy` and `summary.yaml`.

For many datasets at once, such as pseudo-experiments,
`rate_posterior_quantiles` and `rate_upper_limits` compute the same posterior
without sampling. They integrate the likelihood on a grid in `R >= 0`. A coarse
grid is doubled until the likelihood at its end is below 1e-8 of its maximum,
then 1000 points cover the range where it is above that fraction. The result
therefore does not depend on the prior bound, as long as the bound lies above
the grid. Counts can be non-integer (Asimov data) and have shape
`(datasets, groups, bins)` or `(groups, bins)`. `rate_upper_limits` returns one
limit per dataset, in counts/(kg yr); it matches the Stan limit within its Monte
Carlo error.

### Signal systematics

`signal.stan` keeps the signal response at its nominal values.
`stan/signal_systematics.stan` marginalises three parameters common to all
groups:

```text
counts[g, i] ~ Poisson(B_hat[g, i] + R * e * S[g, i](m; delta, w))

e     ~ Normal(1, sigma_eff), e > 0    efficiency
delta ~ Normal(0, 0.3 keV)             peak position, m + delta
w     ~ Normal(0, 0.1 keV)             FWHM_g + w
```

`sigma_eff` is the quadrature sum of the sources under `efficiency_relative_sd`
in `configs/signal_systematics.yaml`, which also holds the other two values. The
prior on `R` stays uniform.

- `bosonic_dm.fitting.systematics` reads the file (`load_signal_systematics`).
- `build_systematics_stan_data` prepares the Stan data. Pass
  `nuisance=NUISANCE_PARAMETERS` to `summarize_signal_fit`, so the convergence
  checks cover all four parameters.
- `marginal_rate_quantiles` computes the same posterior on a grid: Gauss-Hermite
  nodes for `delta` and `w`, and an average over `e` (with a flat prior on `R`,
  `R * e` and `e` are independent in the posterior).

`--systematics configs/signal_systematics.yaml` turns this on in
`stan_grid_comparison.py` (Stan and its grid check) and in
`expected_sensitivity.py` (grid). The toys do not change. The uncertainties are
written to `fit_settings.yaml` and `expected_limits.yaml`, so marginalised and
nominal fits cannot share an output directory. `--only-systematic <name>` of
`expected_sensitivity.py` keeps one source, to see its effect alone.

The median limit over the toys and the Asimov limit can move in opposite
directions: a free peak position lets the fit follow the fluctuations of a toy,
which an Asimov dataset does not have. Quote the median.

### Signal models: absorption plus Compton-like

An ALP or a dark photon of mass `m` deposits about `m` through absorption (one
electron, simulated as `axio-electric`) and through the Compton-like process
`phi + e -> gamma + e` (simulated as `dark-compton`). Both give a peak at `m` in
the same data, so their expected counts add. The efficiencies differ per group,
so they are summed per group before the fit, not after it:

    eps_phi,g(m) = eps_abs,g(m) + xi_phi(m) * eps_C,g(m),   xi_phi = R_C,phi / R_abs,phi

`R_abs,phi` and `R_C,phi` are the theory rates per unit coupling, in 1/(kg d).
With this efficiency the fitted rate `R` is the absorption rate, and the limit
converts to the coupling as `g_phi,90 = R90 / (365.25 * R_abs,phi(m))`, with
`g_phi = g_ae^2` (ALP) or `alpha'/alpha` (dark photon).

Choose a model with `--signal-model alp` or `--signal-model dark-photon` in
`expected_sensitivity.py`, `stan_grid_comparison.py` and
`signal_fit_one_mass.py`; it excludes `--interaction`. The rates are read from
`<inputs_root>/theory/<model>_rates.csv` (or `--rate-table`), a CSV with columns
`mass_keV, rate_abs, rate_compton`; `#` lines are comments. The masses are
limited to the range common to both efficiency tables and the rate table. The
output YAML records `signal_model`, `rate_table` and both `efficiency_tables`.

The simulated grid stops at 1020 keV. `analysis.efficiency_extrapolate_to_keV`
(1022 in `configs/nersc.yaml`) holds every group efficiency, of each channel, at
its last simulated value and uncertainty up to that mass (at most one grid
step).

### Rate table and coupling limits

`bosonic_dm.physics.rates` computes both rates per unit `g_phi`. Absorption
(Pospelov et al., PRD 78, 115012):

    R_abs = K / A * g_ae^2  * (m/keV) * (sigma_pe/b)    (ALP)
    R_abs = K / A * kappa^2 * (keV/m) * (sigma_pe/b)    (dark photon)

`K` comes from the constants: `1.467e19` and `4.68e23` per kg d for
`rho_DM = 0.3 GeV/cm^3`, as PandaX-4T and GERDA 2024 (EPJC 84, 940). GERDA 2020
(PRL 125, 011801) uses the rounded `1.2e19` and `4e23`, so its g limit is ~10%
(ALP) / ~8% (DP) weaker for the same rate. Defaults: `rho_DM = 0.3 GeV/cm^3`,
`A = 76`, `sigma_pe` of Ge from NIST XCOM in
`<inputs_root>/theory/ge_sigma_pe_xcom.csv` (columns `energy_keV, sigma_pe_b`,
log-log interpolation).

Dark Compton scattering (GERDA, EPJC 84, 940, Eqs. 7-10), with `N_e = 32`:

    R_C = K_C * f(m) * (N_e / A) * g_phi * (keV/m)

    f_ALP(m) = m^2 (m + 2 m_e)^2 / (m + m_e)^4
    f_DP(m)  = (m + 2 m_e) (m^2 + 2 m_e m + 2 m_e^2) / (m + m_e)^3

`K_C` also comes from the constants: `1.273e24` (ALP) and `7.783e22` (dark
photon) per kg d; GERDA quotes `1.27e24` and `7.79e22`. `A` and `rho_DM` cancel
in `xi`, which is 1.5 / 1.1 (ALP / DP) at 150 keV and 14 / 24 at 500 keV.

Tables written before 2026-12-23 have `rate_compton = 0`, i.e. `xi = 0`: write
them again and rerun any `--signal-model` scan that used them.
`coupling_limits.py` refuses combined limits whose table has `rate_compton = 0`.

`scripts/coupling_limits.py` converts the output of `expected_sensitivity.py` to
`g = sqrt(R90 / (365.25 * R_abs(m)))` per quantile (the map is monotonic) and
draws the Brazil plot of `g_ae` or `kappa`. It takes the model and rate table
recorded with the limits, or `--model` for absorption-only limits;
`--write-rate-table` builds the table first.

```bash
PYTHONPATH=src pixi run python3 scripts/coupling_limits.py \
    --limits-dir <expected_sensitivity outdir> --model alp --write-rate-table
```

#### Cut acceptance

The simulated efficiencies contain neither the quality cuts nor the loss from
accidental light in the LAr. `--cut-acceptance configs/signal_systematics.yaml`
corrects the couplings for both:

    g = sqrt(R90 / (eps_cut(m) * 365.25 * R_abs(m))),   eps_cut = eps_QC(m) * eps_LAr

This is the only place where the factor enters. The `r90_*` columns stay those
of the fit; the factor is in the column `cut_acceptance` and in the YAML record.
Without the option the script warns that the couplings are not corrected. It
refuses a file without a quality-cut acceptance, or with other uncertainties
than those of the fit.

### Standard expected limits (Stan)

The standard expected limits come from the Stan fits of
`scripts/stan_grid_comparison.py`; the grid posterior of
`expected_sensitivity.py`, on the same toys, is the comparison.

- Signal: absorption plus dark Compton in one fit (`--signal-model`). The run
  stops before the first fit if the rate table has `rate_compton = 0`.
- Masses: `--masses standard`, 123-1021 keV every 2 keV plus 1022 keV. Masses
  within the mask half-width of a gamma line masked in the background fit (read
  from the fit's `summary.yaml`) are not fitted. The test is on the distance
  from the line, so a mass that only touches a masked bin is kept.
- `fit_settings.yaml` in the output directory records the sampler settings and
  the input hashes; a run with others in the same directory is refused.
- `--compare-only` writes `expected_limits.parquet` (`r90_median`, `r90_q025`,
  `r90_q16`, `r90_q84`, `r90_q975`, `r90_median_mcse`, `method = "stan"`) and
  its YAML, or refuses if a mass or a toy is missing.
- Only toys with `passed` enter the quantiles. The table has the failed fraction
  per mass, `failed_above_1pct`, and `median_shifted`, true if dropping the
  failed toys moves the median (Stan limits, or grid limits of the same toys) by
  more than `r90_median_mcse`.

```bash
PYTHONPATH=src pixi run python3 scripts/coupling_limits.py \
    --limits-dir data/v7/sensitivity/stan_alp \
    --grid-limits-dir data/v7/sensitivity/alp
```

The plot has the Stan median and bands and the grid median, with grey spans at
the masked lines, where the curves stop.

### Checking one mass

`scripts/signal_fit_one_mass.py` runs the chain above at one mass from the
pipeline outputs named by a config: the background fits in
`<data_root>/background_fits/`, `eres_dict.yaml` and the detector groups under
`inputs_root`, and the efficiency table in `<data_root>/dictionaries/`.

```bash
PYTHONPATH=src pixi run python3 scripts/signal_fit_one_mass.py \
    --config configs/nersc.yaml --mass 500 --outdir tmp/signal_500
```

It is blinded by default: the observed counts in the window are never fitted,
plotted or written. The script:

1. logs, per group, the exposure, efficiency, moment-matched FWHM, window
   containment, and the window sums of `B_hat` and of the signal template;
2. computes the upper limit on the Asimov dataset (counts = `B_hat`) with the
   grid posterior; Stan needs integer counts, so the Asimov limit is grid only;
3. draws one Poisson toy from `B_hat`, fits it with Stan and with the grid
   posterior, and checks that the two limits agree within 4 Monte Carlo standard
   errors;
4. writes `summary.yaml` and `rate_draws.npy` (the Stan fit of the toy),
   `checks.yaml`, and `window.png` (toy, `B_hat`, and `B_hat + R90 S`).

`--inject R` adds `R * S` to the toy; the posterior should recover `R`
(`injection_pull` in `checks.yaml`, within about ±3). This checks that Python
and Stan see the same data (group and bin order) and that the fit is unbiased
for `R > 0`. It does not check the units of `S`: the same template generates and
fits the toy, so a wrong exposure or efficiency cancels. `--unblind` fits the
observed counts instead of a toy.

The reported limit is conditional on the fixed `B_hat` and the nominal response.
The mass scan, pseudo-experiments and the conversion to a coupling are in
`expected_sensitivity.py` and `coupling_limits.py` (above).
