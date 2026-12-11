# Copyright (C) 2026 Francesco Borra
#

"""Broad-range Stan background fit and its frozen per-bin prediction.

The fixed background used by the signal fits, ``B_hat``, is the per-bin
posterior median of Stan's ``expected_counts``: a summary of the joint
posterior evaluated on every bin, including bins left out of the likelihood.

The linear coefficients ``c0`` and ``cQ`` can be fixed for a run (see
``build_stan_data``): fixing both to zero gives the model without the linear
continuum. ``background_log_density`` mirrors the Stan log posterior in NumPy
for marginal-likelihood estimates (``bosonic_dm.fitting.model_comparison``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from scipy.stats import norm, poisson

from bosonic_dm.constants import AR39_ENDPOINT_KEV, Q_GE76_KEV
from bosonic_dm.fitting.background_shapes import (
    modified_beta_g_cdf,
    primakoff_rosen_cdf,
)
from bosonic_dm.fitting.diagnostics import diagnostics_passed, sampler_diagnostics
from bosonic_dm.fitting.stan_utils import STAN_DIR, sampler_record, software_record
from bosonic_dm.yaml_io import read_yaml, write_yaml

logger = logging.getLogger(__name__)

USABILITY_REMINDER = (
    "Check before trusting this fit: the group exposure counts only "
    "detector/runs with usability 'on', so events from 'ac' or 'off' "
    "detector/runs must already be excluded from the fitted spectrum "
    "(use bosonic_dm.cuts.select_usable / prepare_background_spectra(usable=...)). "
    "Otherwise counts enter without "
    "matching exposure."
)

if TYPE_CHECKING:
    import cmdstanpy

STAN_FILE = STAN_DIR / "background.stan"

RATE_PARAMETERS = ("N_2nu", "N_ar39", "c0", "cQ")
SHAPE_PARAMETERS = ("mu", "sigma", "tau", "base_alpha", "base_beta")
BACKGROUND_PARAMETERS = RATE_PARAMETERS + SHAPE_PARAMETERS
COMPONENTS = ("expected_2nu", "expected_linear", "expected_ar39")
# Parameters that build_stan_data can fix. In Stan each is sampled as the
# length-0/1 array ``<name>_free``; ``<name>`` is the value used by the model.
FIXABLE_PARAMETERS = ("c0", "cQ")
NO_LINEAR = {"c0": 0.0, "cQ": 0.0}
# Stan data entries holding the lognormal prior locations and scales.
_PRIOR_KEYS = (
    "log_rate_prior_mean",
    "log_rate_prior_sd",
    "log_shape_prior_mean",
    "log_shape_prior_sd",
)


@dataclass(frozen=True)
class BackgroundFitSummary:
    """Posterior summary, diagnostics, and fixed background of one group fit."""

    parameters: dict[str, dict[str, float]]
    diagnostics: dict[str, Any]
    passed: bool
    bin_edges: np.ndarray
    used_in_fit: np.ndarray
    b_hat: np.ndarray
    component_medians: dict[str, np.ndarray]
    expected_counts_draws: np.ndarray
    # Observed counts per bin; optional so summaries can be built without data.
    counts: np.ndarray | None = None
    # Parameters fixed for this fit, with their values (empty: full model).
    fixed: dict[str, float] = field(default_factory=dict)


def _validated_fixed(fixed: Mapping[str, float] | None) -> dict[str, float]:
    """Return ``fixed`` as a plain dict after checking names and values."""
    values = {str(name): float(value) for name, value in (fixed or {}).items()}
    unknown = sorted(set(values) - set(FIXABLE_PARAMETERS))
    if unknown:
        msg = f"Only {FIXABLE_PARAMETERS} can be fixed, got {unknown}."
        raise ValueError(msg)
    if not all(np.isfinite(v) and v >= 0 for v in values.values()):
        msg = "Fixed values must be finite and nonnegative."
        raise ValueError(msg)
    return values


def _fixable_entries(held: Mapping[str, float]) -> dict[str, int | float]:
    """Stan data switches and values of the fixable parameters."""
    return {
        **{f"fit_{name}": int(name not in held) for name in FIXABLE_PARAMETERS},
        **{f"{name}_fixed": held.get(name, 0.0) for name in FIXABLE_PARAMETERS},
    }


def _prior_entries(priors: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Prior arrays of ``priors`` under the Stan data keys."""
    return {key: np.asarray(priors[key], dtype=float) for key in _PRIOR_KEYS}


def fixed_parameters(stan_data: Mapping[str, Any]) -> dict[str, float]:
    """Parameters fixed in ``stan_data``, mapped to their fixed values."""
    return {
        name: float(stan_data[f"{name}_fixed"])
        for name in FIXABLE_PARAMETERS
        if int(stan_data[f"fit_{name}"]) == 0
    }


def free_parameters(stan_data: Mapping[str, Any]) -> tuple[str, ...]:
    """Sampled parameters for ``stan_data``, in ``BACKGROUND_PARAMETERS`` order."""
    fixed = fixed_parameters(stan_data)
    return tuple(name for name in BACKGROUND_PARAMETERS if name not in fixed)


def _prefit_values(prefit: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return validated prefit rates and Ar39 shapes in Stan parameter order."""
    c0, c_q = prefit["linear_parameters"]
    rates = np.array([prefit["N_2nu"], prefit["N_ar39"], c0, c_q], dtype=float)
    shapes = np.asarray(prefit["ar39_parameters"], dtype=float)
    if shapes.shape != (len(SHAPE_PARAMETERS),):
        msg = f"ar39_parameters must have {len(SHAPE_PARAMETERS)} entries."
        raise ValueError(msg)
    if not (np.all(rates > 0) and np.all(shapes > 0)):
        msg = "Prefit values must be strictly positive (lognormal priors, positive inits)."
        raise ValueError(msg)
    return rates, shapes


def inits_from_prefit(
    prefit: Mapping[str, Any],
    *,
    chains: int = 4,
    jitter: float = 0.1,
    seed: int = 0,
    fixed: Mapping[str, float] | None = None,
) -> list[dict[str, float | list[float]]]:
    """Per-chain initial values at the prefit, with multiplicative jitter.

    Each parameter starts at ``value * exp(jitter * z)`` with ``z ~ N(0, 1)``
    drawn independently per chain, so chains start near the prefit but not at
    the same point (needed for a meaningful R-hat). ``jitter = 0`` starts every
    chain exactly at the prefit.

    Fixable parameters are initialized through their Stan arrays
    (``c0_free = [value]``); those listed in ``fixed`` are left out, matching
    ``build_stan_data(..., fixed=fixed)``.
    """
    if chains < 1:
        msg = "chains must be at least 1."
        raise ValueError(msg)
    if not (np.isfinite(jitter) and jitter >= 0):
        msg = "jitter must be finite and nonnegative."
        raise ValueError(msg)
    held = _validated_fixed(fixed)
    values = np.concatenate(_prefit_values(prefit))
    rng = np.random.default_rng(seed)
    starts = values * np.exp(jitter * rng.standard_normal((chains, len(values))))
    inits: list[dict[str, float | list[float]]] = []
    for start in starts:
        init: dict[str, float | list[float]] = {}
        for name, value in zip(BACKGROUND_PARAMETERS, map(float, start), strict=True):
            if name in held:
                continue
            if name in FIXABLE_PARAMETERS:
                init[f"{name}_free"] = [value]
            else:
                init[name] = value
        inits.append(init)
    return inits


#: Expected 2vbb counts per unit exposure (counts / kg yr) before the
#: correction factors below; the centre of the ``N_2nu`` rate prior scales
#: linearly with the group exposure.
N2NU_COUNTS_PER_EXPOSURE = 2.4e3
#: Ge-76 enrichment renormalization ``0.90 / 0.88``: the 2vbb rate per exposure
#: comes from GERDA (~88 % Ge-76); LEGEND detectors are ~90 % Ge-76.
N2NU_RATIO_CORRECTION = 0.90 / 0.88
#: Conservative ("bad case") effective-exposure fraction ``0.9`` for LEGEND,
#: covering cut efficiencies, dead layer and similar losses.
N2NU_EXTRA_FACTOR = 0.9
#: Upper energy (keV) of the Ar39-dominated region; counts in bins starting
#: below it estimate the Ar39 normalization (Ar39 endpoint is ~565 keV).
AR39_PRIOR_ENDPOINT_KEV = 565.0


def rate_prior_centres(
    spectrum: Mapping[str, Any],
    exposure: float,
) -> tuple[float, float]:
    """Centres of the ``N_2nu`` and ``N_ar39`` lognormal rate priors.

    Parameters
    ----------
    spectrum
        A ``spectrum_in_range`` group with ``bin_edges`` and
        ``counts_analysis``.
    exposure
        Group exposure in kg yr, e.g. from
        ``bosonic_dm.cuts.compute_group_exposure``.

    Returns
    -------
    tuple[float, float]
        ``(n2nu, ar39)`` in counts, with::

            n2nu = N2NU_COUNTS_PER_EXPOSURE * exposure
                   * N2NU_RATIO_CORRECTION * N2NU_EXTRA_FACTOR
            ar39 = sum(counts_analysis[bin_lo < AR39_PRIOR_ENDPOINT_KEV])
                   / (AR39_PRIOR_ENDPOINT_KEV - bin_edges[0])
                   * AR39_PRIOR_ENDPOINT_KEV

    Notes
    -----
    The counts from the spectrum start (the fit-range start, 100 keV by
    default, giving the script's ``465`` keV window) up to the endpoint are
    extrapolated flat to the full ``[0, 565]`` keV Ar39 spectrum. Bins inside
    the peak-exclusion windows are counted too.
    """
    n2nu = (
        N2NU_COUNTS_PER_EXPOSURE
        * float(exposure)
        * N2NU_RATIO_CORRECTION
        * N2NU_EXTRA_FACTOR
    )
    edges = np.asarray(spectrum["bin_edges"], dtype=float)
    counts = np.asarray(spectrum["counts_analysis"], dtype=float)
    mask = edges[:-1] < AR39_PRIOR_ENDPOINT_KEV
    window_width_keV = AR39_PRIOR_ENDPOINT_KEV - float(edges[0])
    if window_width_keV <= 0:
        msg = (
            f"Spectrum starts at {edges[0]} keV, at or above the Ar39 endpoint "
            f"{AR39_PRIOR_ENDPOINT_KEV} keV"
        )
        raise ValueError(msg)
    ar39 = float(np.sum(counts[mask])) / window_width_keV * AR39_PRIOR_ENDPOINT_KEV
    return float(n2nu), ar39


def priors_from_prefit(
    prefit: Mapping[str, Any],
    *,
    rate_sd: float = 1.0,
    shape_sd: float = 0.5,
) -> dict[str, np.ndarray]:
    """Centre lognormal priors on a curve_fit prefit, read by key name.

    Parameters
    ----------
    prefit
        One group's ``fit_ar`` entry with ``N_2nu``, ``N_ar39``,
        ``linear_parameters`` (``c0, cQ``), and ``ar39_parameters``
        (``mu, sigma, tau, base_alpha, base_beta``). Values are in counts,
        as fitted on ``counts_analysis``.
    rate_sd, shape_sd
        Prior standard deviations in log space for rates and Ar39 shapes.
    """
    rates, shapes = _prefit_values(prefit)
    if not (rate_sd > 0 and shape_sd > 0):
        msg = "Prior standard deviations must be strictly positive."
        raise ValueError(msg)
    return {
        "log_rate_prior_mean": np.log(rates),
        "log_rate_prior_sd": np.full(len(RATE_PARAMETERS), float(rate_sd)),
        "log_shape_prior_mean": np.log(shapes),
        "log_shape_prior_sd": np.full(len(SHAPE_PARAMETERS), float(shape_sd)),
    }


def build_stan_data(
    spectrum: Mapping[str, Any],
    priors: Mapping[str, Any],
    *,
    counts_key: str = "counts_analysis",
    q_value_keV: float = Q_GE76_KEV,
    ar39_loc_keV: float = 0.0,
    ar39_scale_keV: float = AR39_ENDPOINT_KEV,
    fixed: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build ``background.stan`` data from a prepared group spectrum.

    ``spectrum`` is a ``prepare_background_spectra`` or ``spectrum_in_range``
    group. Its ``fit_mask`` becomes ``use_bin``, so peak windows keep their
    real counts but are left out of the likelihood.

    ``fixed`` maps parameters from ``FIXABLE_PARAMETERS`` to values in
    counts/keV. A fixed parameter is removed from the sampled space and its
    prior entry is ignored, as for a fixed parameter in BAT. ``NO_LINEAR``
    (``{"c0": 0.0, "cQ": 0.0}``) gives the model without the linear
    continuum. The same ``priors`` can be used for every variant, so the
    shared parameters keep identical priors.
    """
    edges = np.asarray(spectrum["bin_edges"], dtype=float)
    counts = np.asarray(spectrum[counts_key])
    use_bin = np.asarray(spectrum["fit_mask"], dtype=bool)
    if counts.shape != use_bin.shape or len(edges) != len(counts) + 1:
        msg = "Counts, fit_mask, and bin_edges have inconsistent lengths."
        raise ValueError(msg)
    if np.any(np.diff(edges) <= 0) or edges[0] < 0 or edges[-1] > q_value_keV:
        msg = "Bin edges must increase strictly and lie within [0, Q]."
        raise ValueError(msg)
    if not use_bin.any():
        msg = "At least one bin must be used in the fit."
        raise ValueError(msg)
    if np.any(counts < 0) or not np.all(np.equal(np.mod(counts, 1), 0)):
        msg = "Counts must be nonnegative integers."
        raise ValueError(msg)
    held = _validated_fixed(fixed)
    return {
        "n_bins": len(counts),
        "edges": edges,
        "counts": counts.astype(int),
        "use_bin": use_bin.astype(int),
        "Q": float(q_value_keV),
        "loc": float(ar39_loc_keV),
        "scale": float(ar39_scale_keV),
        **_fixable_entries(held),
        **_prior_entries(priors),
    }


def run_background_fit(
    model: cmdstanpy.CmdStanModel,
    stan_data: Mapping[str, Any],
    *,
    seed: int,
    chains: int = 4,
    iter_warmup: int = 1000,
    iter_sampling: int = 1000,
    adapt_delta: float = 0.9,
    max_treedepth: int = 12,
    output_dir: str | Path | None = None,
    show_progress: bool = False,
    inits: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    sig_figs: int | None = None,
) -> cmdstanpy.CmdStanMCMC:
    """Sample the background posterior for one detector group.

    ``max_treedepth`` caps the NUTS trajectory length (Stan's default is 10).

    ``inits`` is optional: one mapping for all chains, one mapping per chain
    (e.g. from ``inits_from_prefit``), or ``None`` for Stan's default random
    initialization. ``sig_figs`` sets the precision of the CmdStan output
    (default 6 significant figures).
    """
    logger.warning(USABILITY_REMINDER)
    if inits is not None and not isinstance(inits, Mapping):
        inits = [dict(init) for init in inits]
        if len(inits) != chains:
            msg = f"Got {len(inits)} per-chain inits for {chains} chains."
            raise ValueError(msg)
    elif inits is not None:
        inits = dict(inits)
    return model.sample(
        data=dict(stan_data),
        inits=inits,
        chains=chains,
        parallel_chains=chains,
        iter_warmup=iter_warmup,
        iter_sampling=iter_sampling,
        adapt_delta=adapt_delta,
        max_treedepth=max_treedepth,
        seed=seed,
        output_dir=None if output_dir is None else str(output_dir),
        show_progress=show_progress,
        sig_figs=sig_figs,
    )


def to_inference_data(fit: cmdstanpy.CmdStanMCMC, stan_data: Mapping[str, Any]) -> Any:
    """Convert a fit to ArviZ, pairing ``log_lik`` with the fitted bins only."""
    import arviz as az  # noqa: PLC0415

    use_bin = np.asarray(stan_data["use_bin"], dtype=bool)
    bin_variables = ("counts_rep", "expected_counts", *COMPONENTS)
    return az.from_cmdstanpy(
        posterior=fit,
        posterior_predictive=["counts_rep"],
        observed_data={"counts": np.asarray(stan_data["counts"])[use_bin]},
        log_likelihood={"counts": "log_lik"},
        coords={
            "energy_bin": np.arange(stan_data["n_bins"]),
            "fit_bin": np.flatnonzero(use_bin),
        },
        dims={
            **{name: ["energy_bin"] for name in bin_variables},
            "counts": ["fit_bin"],
            "log_lik": ["fit_bin"],
        },
    )


def summarize_background_fit(
    fit: cmdstanpy.CmdStanMCMC,
    stan_data: Mapping[str, Any],
    *,
    n_saved_draws: int = 200,
    seed: int = 0,
    r_hat_max: float = 1.01,
    ess_min: float = 400.0,
    e_bfmi_min: float = 0.3,
) -> BackgroundFitSummary:
    """Summarize parameters and diagnostics, and freeze ``B_hat``.

    The pass flag uses the screening targets in ``stan/README.md``. ``B_hat``
    is the per-bin posterior median of ``expected_counts`` over all bins.
    A random thinned subset of the ``expected_counts`` draws is kept for
    background-uncertainty studies. Parameters and diagnostics cover the free
    parameters only; components that are identically zero (``expected_linear``
    with ``c0 = cQ = 0``) are left out of ``component_medians``.
    """
    import arviz as az  # noqa: PLC0415

    names = free_parameters(stan_data)
    table = az.summary(
        to_inference_data(fit, stan_data),
        var_names=list(names),
        ci_prob=0.95,
        ci_kind="eti",
        round_to="none",
    )
    parameters = {}
    for name in names:
        draws = fit.stan_variable(name)
        parameters[name] = {
            "median": float(np.median(draws)),
            "eti95_lb": float(table.loc[name, "eti95_lb"]),
            "eti95_ub": float(table.loc[name, "eti95_ub"]),
            "r_hat": float(table.loc[name, "r_hat"]),
            "ess_bulk": float(table.loc[name, "ess_bulk"]),
            "ess_tail": float(table.loc[name, "ess_tail"]),
        }

    diagnostics = sampler_diagnostics(fit, parameters)
    passed = diagnostics_passed(
        diagnostics, r_hat_max=r_hat_max, ess_min=ess_min, e_bfmi_min=e_bfmi_min
    )

    expected = fit.stan_variable("expected_counts")
    rng = np.random.default_rng(seed)
    keep = np.sort(
        rng.choice(len(expected), size=min(n_saved_draws, len(expected)), replace=False)
    )
    component_draws = {name: fit.stan_variable(name) for name in COMPONENTS}
    return BackgroundFitSummary(
        parameters=parameters,
        diagnostics=diagnostics,
        passed=bool(passed),
        bin_edges=np.asarray(stan_data["edges"], dtype=float),
        counts=np.asarray(stan_data["counts"], dtype=int),
        used_in_fit=np.asarray(stan_data["use_bin"], dtype=bool),
        b_hat=np.median(expected, axis=0),
        component_medians={
            name: np.median(draws, axis=0)
            for name, draws in component_draws.items()
            if np.any(draws != 0)
        },
        expected_counts_draws=expected[keep],
        fixed=fixed_parameters(stan_data),
    )


def _excluded_intervals(edges: np.ndarray, used: np.ndarray) -> list[list[float]]:
    """Merge consecutive unused bins into ``[low, high]`` energy intervals."""
    intervals: list[list[float]] = []
    for b in np.flatnonzero(~used):
        if intervals and intervals[-1][1] == edges[b]:
            intervals[-1][1] = float(edges[b + 1])
        else:
            intervals.append([float(edges[b]), float(edges[b + 1])])
    return intervals


def save_background_fit(
    fit: cmdstanpy.CmdStanMCMC,
    summary: BackgroundFitSummary,
    stan_data: Mapping[str, Any],
    output_dir: str | Path,
    *,
    provenance: Mapping[str, Any] | None = None,
    stan_file: str | Path = STAN_FILE,
) -> dict[str, Path]:
    """Write the posterior, ``B_hat`` table, thinned draws, and a YAML summary.

    Files written in ``output_dir``: ``posterior.nc`` (ArviZ),
    ``bhat.parquet`` (bin edges, ``B_hat``, ``used_in_fit``, component
    medians), ``expected_counts_draws.npy`` (thinned draws, shape
    ``(draws, bins)``), and ``summary.yaml``. ``provenance`` is copied into the
    YAML summary, e.g. group name, input dataset, peak list and window.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "posterior": output / "posterior.nc",
        "bhat": output / "bhat.parquet",
        "draws": output / "expected_counts_draws.npy",
        "summary": output / "summary.yaml",
    }

    to_inference_data(fit, stan_data).to_netcdf(paths["posterior"])
    edges = summary.bin_edges
    pl.DataFrame(
        {
            "bin_lo_keV": edges[:-1],
            "bin_hi_keV": edges[1:],
            "counts": np.asarray(stan_data["counts"]),
            "used_in_fit": summary.used_in_fit,
            "B_hat": summary.b_hat,
            **{
                f"{name}_median": values
                for name, values in summary.component_medians.items()
            },
        }
    ).write_parquet(paths["bhat"])
    np.save(paths["draws"], summary.expected_counts_draws)

    write_yaml(
        {
            "b_hat_rule": "per-bin posterior median of expected_counts",
            "passed_diagnostics": summary.passed,
            "diagnostics": summary.diagnostics,
            "parameters": summary.parameters,
            "fit_range_keV": [float(edges[0]), float(edges[-1])],
            "fixed_parameters": dict(summary.fixed),
            "n_bins": int(stan_data["n_bins"]),
            "n_fit_bins": int(summary.used_in_fit.sum()),
            "excluded_intervals_keV": _excluded_intervals(edges, summary.used_in_fit),
            "fixed_inputs": {
                "Q_keV": stan_data["Q"],
                "ar39_loc_keV": stan_data["loc"],
                "ar39_scale_keV": stan_data["scale"],
            },
            "priors": {key: stan_data[key] for key in _PRIOR_KEYS},
            "sampler": sampler_record(fit),
            "software": software_record(stan_file),
            "provenance": dict(provenance or {}),
            "files": {name: path.name for name, path in paths.items()},
        },
        paths["summary"],
    )
    return paths


def load_background_fit(output_dir: str | Path) -> BackgroundFitSummary:
    """Rebuild a ``BackgroundFitSummary`` from ``save_background_fit`` files.

    Reads ``summary.yaml``, ``bhat.parquet``, and ``expected_counts_draws.npy``
    in ``output_dir``. The full posterior stays in ``posterior.nc``; open it
    with ``xarray.open_datatree`` when needed.
    """
    output = Path(output_dir)
    record = read_yaml(output / "summary.yaml")
    table = pl.read_parquet(output / "bhat.parquet")
    lo, hi = table["bin_lo_keV"].to_numpy(), table["bin_hi_keV"].to_numpy()
    components = [
        column.removesuffix("_median")
        for column in table.columns
        if column.endswith("_median")
    ]
    return BackgroundFitSummary(
        parameters=record["parameters"],
        diagnostics=record["diagnostics"],
        passed=bool(record["passed_diagnostics"]),
        bin_edges=np.append(lo, hi[-1]),
        counts=table["counts"].to_numpy(),
        used_in_fit=table["used_in_fit"].to_numpy(),
        b_hat=table["B_hat"].to_numpy(),
        component_medians={
            name: table[f"{name}_median"].to_numpy() for name in components
        },
        expected_counts_draws=np.load(output / "expected_counts_draws.npy"),
        fixed={
            str(name): float(value)
            for name, value in (record.get("fixed_parameters") or {}).items()
        },
    )


def load_stan_data(output_dir: str | Path) -> dict[str, Any]:
    """Rebuild the fitted ``stan_data`` from ``save_background_fit`` files.

    Reads ``summary.yaml`` (fixed inputs, priors, fixed parameters) and
    ``bhat.parquet`` (bin edges, counts, ``used_in_fit``) in ``output_dir``.
    The result has the keys and values of the ``build_stan_data`` output that
    was fitted, so a saved fit can be compared or plotted without rerunning
    the spectrum preparation.
    """
    output = Path(output_dir)
    record = read_yaml(output / "summary.yaml")
    table = pl.read_parquet(output / "bhat.parquet")
    lo, hi = table["bin_lo_keV"].to_numpy(), table["bin_hi_keV"].to_numpy()
    held = _validated_fixed(record.get("fixed_parameters"))
    inputs = record["fixed_inputs"]
    priors = record["priors"]
    return {
        "n_bins": len(table),
        "edges": np.append(lo, hi[-1]).astype(float),
        "counts": table["counts"].to_numpy().astype(int),
        "use_bin": table["used_in_fit"].to_numpy().astype(int),
        "Q": float(inputs["Q_keV"]),
        "loc": float(inputs["ar39_loc_keV"]),
        "scale": float(inputs["ar39_scale_keV"]),
        **_fixable_entries(held),
        **_prior_entries(priors),
    }


def background_log_density(
    theta_unconstrained: np.ndarray | Sequence[Sequence[float]],
    stan_data: Mapping[str, Any],
    *,
    chunk_size: int = 500,
) -> np.ndarray:
    """Full log posterior density of ``background.stan`` on the unconstrained scale.

    NumPy mirror of Stan's ``lp__`` (with all normalizing constants and the
    Jacobian), vectorized over draws. Every parameter is positive, so the
    unconstrained value is ``log(theta)``; the lognormal prior times the
    Jacobian of ``exp`` is a normal density in ``log(theta)``.

    Parameters
    ----------
    theta_unconstrained
        Shape ``(n, k)``: ``log`` of the free parameters, in
        ``free_parameters(stan_data)`` order.
    stan_data
        Output of ``build_stan_data``; fixed parameters take their values here.
    chunk_size
        Draws evaluated at once, bounding memory to ``chunk_size * n_bins``.

    Returns
    -------
    np.ndarray
        Shape ``(n,)``.
    """
    names = free_parameters(stan_data)
    theta = np.atleast_2d(np.asarray(theta_unconstrained, dtype=float))
    if theta.ndim != 2 or theta.shape[1] != len(names):
        msg = f"Expected draws of shape (n, {len(names)}) for {names}."
        raise ValueError(msg)

    prior_mean, prior_sd = _log_priors(stan_data)
    log_prior = norm.logpdf(
        theta,
        [prior_mean[name] for name in names],
        [prior_sd[name] for name in names],
    ).sum(axis=1)

    used = np.asarray(stan_data["use_bin"], dtype=bool)
    counts = np.asarray(stan_data["counts"], dtype=float)[used]
    values = np.exp(theta)
    log_lik = np.empty(len(theta))
    for start in range(0, len(theta), chunk_size):
        chunk = values[start : start + chunk_size]
        components = expected_components(
            {name: chunk[:, k] for k, name in enumerate(names)}, stan_data
        )
        expected = sum(components[name] for name in COMPONENTS)
        log_lik[start : start + chunk_size] = poisson.logpmf(
            counts, expected[:, used]
        ).sum(axis=1)
    return log_prior + log_lik


def _log_priors(
    stan_data: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Lognormal prior location and scale (log space) of every parameter."""
    means = np.concatenate(
        [stan_data["log_rate_prior_mean"], stan_data["log_shape_prior_mean"]]
    )
    sds = np.concatenate(
        [stan_data["log_rate_prior_sd"], stan_data["log_shape_prior_sd"]]
    )
    return (
        dict(zip(BACKGROUND_PARAMETERS, map(float, means), strict=True)),
        dict(zip(BACKGROUND_PARAMETERS, map(float, sds), strict=True)),
    )


def expected_components(
    parameters: Mapping[str, ArrayLike], stan_data: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Expected counts per bin of each background component.

    NumPy mirror of Stan's ``expected_2nu``, ``expected_linear`` and
    ``expected_ar39`` (keys of ``COMPONENTS``), over all bins.

    Parameters
    ----------
    parameters
        Values of the free parameters of ``stan_data``: scalars or arrays of
        shape ``(n,)``. Fixed parameters take their values from
        ``stan_data``, as in Stan.
    stan_data
        Output of ``build_stan_data``.

    Returns
    -------
    dict[str, np.ndarray]
        Shape ``(n, n_bins)`` for each component (``n = 1`` for scalars).
    """
    values = {**parameters, **fixed_parameters(stan_data)}
    missing = [name for name in BACKGROUND_PARAMETERS if name not in values]
    if missing:
        msg = f"Missing values for {missing}."
        raise ValueError(msg)
    p = {
        name: np.asarray(values[name], dtype=float).reshape(-1, 1)
        for name in BACKGROUND_PARAMETERS
    }
    n = max(len(column) for column in p.values())

    edges = np.asarray(stan_data["edges"], dtype=float)
    q_value = float(stan_data["Q"])
    width = np.diff(edges)
    midpoint_fraction = (edges[1:] + edges[:-1]) / (2 * q_value)
    pr_probability = np.diff(primakoff_rosen_cdf(edges, q_value))
    ar39_cdf = modified_beta_g_cdf(
        edges[None, :],
        p["mu"],
        p["sigma"],
        p["tau"],
        p["base_alpha"],
        p["base_beta"],
        float(stan_data["loc"]),
        float(stan_data["scale"]),
    )
    components = {
        "expected_2nu": p["N_2nu"] * pr_probability,
        "expected_linear": p["c0"] * (width * (1 - midpoint_fraction))
        + p["cQ"] * (width * midpoint_fraction),
        "expected_ar39": p["N_ar39"] * np.diff(ar39_cdf, axis=1),
    }
    return {
        name: np.broadcast_to(value, (n, len(width))).copy()
        for name, value in components.items()
    }


@dataclass(frozen=True)
class PriorPredictive:
    """Draws from the prior and the prior-predictive distribution of a fit."""

    # Free parameters, shape (draws,) each.
    parameters: dict[str, np.ndarray]
    # Expected counts per component and in total, shape (draws, n_bins).
    components: dict[str, np.ndarray]
    expected_counts: np.ndarray
    # Poisson counts drawn from expected_counts, shape (draws, n_bins).
    counts_rep: np.ndarray
    # Prior draws dropped because their expected counts were not finite.
    n_rejected: int


def sample_prior_predictive(
    stan_data: Mapping[str, Any], n_draws: int = 1000, *, seed: int = 0
) -> PriorPredictive:
    """Draw from the lognormal priors of ``stan_data`` and predict the spectrum.

    Free parameters are drawn from their priors; fixed parameters (e.g.
    ``NO_LINEAR``) keep their values, as in the fit. The expected counts use
    the same NumPy mirror of ``background.stan`` as ``background_log_density``,
    so no Stan run is needed. Draws whose expected counts are not finite are
    dropped and counted in ``n_rejected``.
    """
    names = free_parameters(stan_data)
    prior_mean, prior_sd = _log_priors(stan_data)
    rng = np.random.default_rng(seed)
    draws = rng.lognormal(
        [prior_mean[name] for name in names],
        [prior_sd[name] for name in names],
        size=(int(n_draws), len(names)),
    )
    components = expected_components(
        {name: draws[:, k] for k, name in enumerate(names)}, stan_data
    )
    expected = sum(components[name] for name in COMPONENTS)
    keep = np.all(np.isfinite(expected) & (expected >= 0), axis=1)
    expected = expected[keep]
    return PriorPredictive(
        parameters={name: draws[keep, k] for k, name in enumerate(names)},
        components={name: value[keep] for name, value in components.items()},
        expected_counts=expected,
        counts_rep=rng.poisson(expected),
        n_rejected=int((~keep).sum()),
    )


@dataclass(frozen=True)
class PredictiveCheck:
    """One posterior predictive test statistic, paired draw by draw.

    For posterior draw ``s``, ``observed[s]`` is ``T(y, theta_s)`` and
    ``replicated[s]`` is ``T(y_rep_s, theta_s)``.
    """

    label: str
    observed: np.ndarray
    replicated: np.ndarray

    @property
    def p_value(self) -> float:
        """Bayesian p-value ``P(T_rep >= T_obs)``; near 0 or 1 flags a misfit."""
        return float(np.mean(self.replicated >= self.observed))


def _poisson_deviance(counts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """``2 sum [n ln(n / mu) - (n - mu)]`` per draw.

    A bin with ``n = 0`` contributes ``2 mu``; bins with ``mu = 0`` contribute
    zero (they cannot hold counts under the model).
    """
    n = np.broadcast_to(counts, np.shape(expected)).astype(float)
    mu = np.asarray(expected, dtype=float)
    positive = mu > 0
    safe_mu = np.where(positive, mu, 1.0)
    safe_n = np.where(n > 0, n, 1.0)
    log_term = np.where(n > 0, n * np.log(safe_n / safe_mu), 0.0)
    terms = np.where(positive, 2.0 * (log_term - (n - mu)), 0.0)
    return terms.sum(axis=-1)


def posterior_predictive_checks(
    counts: ArrayLike,
    counts_rep: ArrayLike,
    expected_counts: ArrayLike,
    use_bin: ArrayLike,
) -> dict[str, PredictiveCheck]:
    """Posterior predictive check of a background fit, on the fitted bins.

    The test statistic is the Poisson deviance ``D(y, theta)`` of the fitted
    bins, the likelihood-ratio statistic against the saturated model. For
    each posterior draw it is computed on the data and on the replicated
    counts of that draw (Gelman, Meng and Stern 1996); the Bayesian p-value
    is ``P(D(y_rep, theta) >= D(y, theta) | y)``.

    Parameters
    ----------
    counts
        Observed counts per bin, shape ``(n_bins,)``.
    counts_rep
        Replicated counts ``Poisson(expected_counts)`` from Stan, shape
        ``(draws, n_bins)``.
    expected_counts
        Posterior draws of the expected counts, paired with ``counts_rep``.
    use_bin
        Bins that entered the likelihood; the others are ignored.

    Returns
    -------
    dict
        ``{"deviance": PredictiveCheck}``.
    """
    n = np.asarray(counts, dtype=float)
    rep = np.asarray(counts_rep, dtype=float)
    mu = np.asarray(expected_counts, dtype=float)
    used = np.asarray(use_bin, dtype=bool)
    if rep.ndim != 2 or rep.shape != mu.shape or rep.shape[1] != n.size:
        msg = (
            f"counts_rep {rep.shape} and expected_counts {mu.shape} must both "
            f"have shape (draws, {n.size})."
        )
        raise ValueError(msg)
    if used.shape != n.shape:
        msg = "use_bin needs one entry per bin."
        raise ValueError(msg)
    return {
        "deviance": PredictiveCheck(
            label="Poisson deviance, fitted bins",
            observed=_poisson_deviance(n[used], mu[:, used]),
            replicated=_poisson_deviance(rep[:, used], mu[:, used]),
        )
    }


@dataclass(frozen=True)
class LooPitCheck:
    """Leave-one-out PIT values of the fitted bins and their uniformity test.

    ``pit`` and ``pareto_k`` have one entry per fitted bin, in bin order;
    ``edges`` and ``use_bin`` describe the full spectrum, so the masked
    windows can be drawn.
    """

    pit: np.ndarray
    pareto_k: np.ndarray
    edges: np.ndarray
    use_bin: np.ndarray
    p_value: float
    method: str

    @property
    def energy(self) -> np.ndarray:
        """Bin centres of the fitted bins in keV."""
        centres = 0.5 * (self.edges[:-1] + self.edges[1:])
        return centres[self.use_bin]


def loo_pit_check(
    counts: ArrayLike,
    expected_counts: ArrayLike,
    use_bin: ArrayLike,
    edges: ArrayLike,
    *,
    seed: int = 0,
    method: str = "pot_c",
) -> LooPitCheck:
    """LOO-PIT of a background fit, one value per fitted bin.

    For bin ``i`` the PIT is ``P(y~_i < y_i | y_-i) + V_i P(y~_i = y_i | y_-i)``
    with ``V_i ~ U(0, 1)``, the randomized PIT for counts (Czado et al. 2009).
    The leave-one-out predictive distribution is the posterior mixture of
    ``Poisson(mu_si)`` reweighted with the PSIS weights of bin ``i``
    (Vehtari et al. 2017). The Poisson CDF of every draw is used directly,
    rather than counting replicated draws: with a few thousand draws a bin
    whose PIT lies below ``1 / draws`` would otherwise get exactly 0 and
    break the uniformity test.

    The values are uniform if the model is calibrated. ``p_value`` is the
    p-value of the uniformity test of ArviZ (``method``, default ``pot_c``,
    Tasso et al. 2026); it is not a Bayesian p-value.

    Parameters
    ----------
    counts
        Observed counts per bin, shape ``(n_bins,)``.
    expected_counts
        Posterior draws of the expected counts, shape ``(draws, n_bins)``.
    use_bin
        Bins that entered the likelihood.
    edges
        Bin edges in keV, shape ``(n_bins + 1,)``.
    seed
        Seed of the randomization ``V_i``.
    method
        Uniformity test of ``azstats.uniformity_test``.
    """
    import arviz_stats  # noqa: F401, PLC0415  (registers the azstats accessor)
    import xarray as xr  # noqa: PLC0415

    n = np.asarray(counts, dtype=float)
    mu_all = np.asarray(expected_counts, dtype=float)
    used = np.asarray(use_bin, dtype=bool)
    edge_values = np.asarray(edges, dtype=float)
    if mu_all.ndim != 2 or mu_all.shape[1] != n.size:
        msg = f"expected_counts {mu_all.shape} must have shape (draws, {n.size})."
        raise ValueError(msg)
    if used.shape != n.shape or edge_values.size != n.size + 1:
        msg = "use_bin needs one entry per bin and edges one more."
        raise ValueError(msg)

    y = n[used]
    mu = mu_all[:, used]
    log_ratios = xr.DataArray(-poisson.logpmf(y, mu), dims=["draw", "fit_bin"])
    log_weights, pareto_k = log_ratios.azstats.psislw(dim=["draw"])
    weights = np.exp(log_weights.transpose("draw", "fit_bin").to_numpy())
    weights /= weights.sum(axis=0)
    below = (weights * poisson.cdf(y - 1, mu)).sum(axis=0)
    at = (weights * poisson.pmf(y, mu)).sum(axis=0)
    v = np.random.default_rng(seed).uniform(size=y.size)
    pit = np.clip(below + v * at, 0.0, 1.0)

    p_value, _, _ = xr.DataArray(pit, dims=["fit_bin"]).azstats.uniformity_test(
        dim="fit_bin", method=method
    )
    return LooPitCheck(
        pit=pit,
        pareto_k=np.asarray(pareto_k, dtype=float),
        edges=edge_values,
        use_bin=used,
        p_value=float(p_value),
        method=method,
    )


def predictive_check_summary(
    checks: Mapping[str, PredictiveCheck],
    loo_pit: LooPitCheck | None = None,
) -> dict[str, dict[str, Any]]:
    """Plain record of the checks, e.g. for YAML.

    Posterior predictive checks give a ``bayesian_p_value``; the LOO-PIT
    gives the ``uniformity_p_value`` of its test, a frequentist p-value of
    the PIT values, the Pareto k-hat of its PSIS weights, and the number of
    bins whose quantile residual ``Phi^-1(PIT)`` exceeds 3 in absolute value,
    with the number expected under the model.
    """
    record: dict[str, dict[str, Any]] = {
        key: {
            "label": check.label,
            "bayesian_p_value": check.p_value,
            "observed_median": float(np.median(check.observed)),
            "replicated_median": float(np.median(check.replicated)),
        }
        for key, check in checks.items()
    }
    if loo_pit is not None:
        z = norm.ppf(np.clip(loo_pit.pit, 1e-12, 1 - 1e-12))
        record["loo_pit"] = {
            "uniformity_p_value": loo_pit.p_value,
            "method": loo_pit.method,
            "n_bins": int(loo_pit.pit.size),
            "max_pareto_k": float(np.max(loo_pit.pareto_k)),
            "n_pareto_k_above_0p7": int(np.sum(loo_pit.pareto_k > 0.7)),
            "n_abs_z_above_3": int(np.sum(np.abs(z) > 3)),
            "expected_abs_z_above_3": float(2 * norm.sf(3) * z.size),
        }
    return record
