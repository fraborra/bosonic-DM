# Copyright (C) 2026 Francesco Borra
#

"""Signal systematics: values file, marginalised grid and Stan model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm, poisson

from bosonic_dm.fitting.sensitivity import expected_limits, stan_limits
from bosonic_dm.fitting.signal_fit import (
    CONDITIONAL_LABEL,
    MARGINAL_LABEL,
    STAN_GRID_AGREEMENT_MCSE,
    build_signal_stan_data,
    build_systematics_stan_data,
    marginal_rate_quantiles,
    rate_posterior_quantiles,
)
from bosonic_dm.fitting.signal_template import (
    BackgroundPrediction,
    GroupEfficiency,
    GroupSignalInputs,
    SignalWindow,
    gaussian_bin_probabilities,
    varied_signal_template,
)
from bosonic_dm.fitting.systematics import (
    CutAcceptance,
    SignalSystematics,
    load_cut_acceptance,
    load_signal_systematics,
)
from bosonic_dm.yaml_io import write_yaml

VALUES_FILE = (
    Path(__file__).resolve().parents[1] / "configs" / "signal_systematics.yaml"
)
MASS = 500.0
EDGES = np.arange(488.0, 513.0)
TYPICAL = SignalSystematics({"active_volume": 0.04}, 0.3, 0.1)


def _window(
    use_bin: np.ndarray | None = None,
    b_levels: tuple[float, ...] = (6.0, 2.0),
    fwhms: tuple[float, ...] = (1.5, 2.2),
) -> SignalWindow:
    n_bins = len(EDGES) - 1
    groups = {}
    for g, (level, fwhm) in enumerate(zip(b_levels, fwhms, strict=True)):
        sigma = fwhm / np.sqrt(8 * np.log(2))
        probabilities = gaussian_bin_probabilities(EDGES, MASS, sigma)
        groups[f"g{g}"] = GroupSignalInputs(
            counts=np.zeros(n_bins, dtype=np.int64),
            b_hat=np.full(n_bins, level),
            signal_template=(10.0 - 4 * g) * 0.9 * probabilities,
            use_bin=np.ones(n_bins, dtype=bool) if use_bin is None else use_bin,
            exposure_kg_yr=10.0 - 4 * g,
            efficiency=0.9,
            efficiency_unc=0.0,
            efficiency_exposure_kg_yr=10.0 - 4 * g,
            fwhm_keV=fwhm,
            fwhm_unc_keV=0.0,
            sigma_keV=float(sigma),
            centroid_keV=MASS,
            centroid_offset_keV=0.0,
            centroid_offset_unc_keV=0.0,
            centroid_offset_extrapolated=False,
            window_containment=float(probabilities.sum()),
        )
    return SignalWindow(MASS, 12.5, EDGES.copy(), groups, {})


def _toys(window: SignalWindow, n_toys: int, seed: int = 5) -> np.ndarray:
    b_hat = window.stacked("b_hat")
    return np.random.default_rng(seed).poisson(b_hat, size=(n_toys, *b_hat.shape))


# --- values file ------------------------------------------------------------


def test_repository_file_holds_the_decided_values() -> None:
    systematics = load_signal_systematics(VALUES_FILE)
    assert systematics.efficiency_relative_sd["active_volume"] == 0.04
    assert systematics.efficiency_relative_sd["lar_veto"] == pytest.approx(
        0.5 / 93.3, rel=1e-2
    )
    assert systematics.energy_scale_sd_keV == 0.3
    assert systematics.fwhm_sd_keV == 0.1
    known = [v for v in systematics.efficiency_relative_sd.values() if v is not None]
    assert systematics.efficiency_sd == pytest.approx(np.hypot.reduce(known))
    assert float(load_cut_acceptance(VALUES_FILE).at(500.0)) == pytest.approx(
        0.975 * 0.933
    )


def test_only_keeps_one_source() -> None:
    both = SignalSystematics({"a": 0.03, "b": 0.04, "c": None}, 0.3, 0.1)
    assert both.efficiency_sd == pytest.approx(0.05)
    assert both.missing == ["c"]
    alone = both.only("b")
    assert alone.efficiency_sd == pytest.approx(0.04)
    assert (alone.energy_scale_sd_keV, alone.fwhm_sd_keV) == (0.0, 0.0)
    scale = both.only("energy_scale")
    assert (scale.efficiency_sd, scale.energy_scale_sd_keV) == (0.0, 0.3)
    with pytest.raises(ValueError, match="no value yet"):
        both.only("c")
    with pytest.raises(ValueError, match="Unknown systematic"):
        both.only("binning")


def _values(**cut_acceptance: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "efficiency_relative_sd": {"active_volume": 0.04},
        "energy_scale_sd_keV": 0.3,
        "fwhm_sd_keV": 0.1,
        "cut_acceptance": cut_acceptance,
    }


def test_cut_acceptance_number_and_table(tmp_path: Path) -> None:
    path = tmp_path / "values.yaml"
    write_yaml(_values(lar_veto=0.933, quality_cuts=0.975), path)
    np.testing.assert_allclose(
        load_cut_acceptance(path).at(np.array([150.0, 500.0])), 0.933 * 0.975
    )
    table = {"energy_keV": [200.0, 400.0], "acceptance": [0.94, 0.98]}
    write_yaml(_values(lar_veto=0.5, quality_cuts=table), path)
    acceptance = load_cut_acceptance(path)
    np.testing.assert_allclose(
        acceptance.at(np.array([100.0, 300.0, 900.0])), [0.47, 0.48, 0.49]
    )
    assert acceptance.record() == {"lar_veto": 0.5, "quality_cuts": table}


def test_missing_or_wrong_values_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "values.yaml"
    write_yaml(_values(lar_veto=0.933, quality_cuts=None), path)
    with pytest.raises(ValueError, match=r"no cut acceptance for \['quality_cuts'\]"):
        load_cut_acceptance(path)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        CutAcceptance(lar_veto=93.3, quality_cuts=0.975)
    with pytest.raises(ValueError, match="increase strictly"):
        CutAcceptance(0.9, ((300.0, 200.0), (0.9, 0.9)))
    with pytest.raises(ValueError, match="nonnegative"):
        SignalSystematics({}, -0.3)
    write_yaml({"schema_version": 2}, path)
    with pytest.raises(ValueError, match="version 1"):
        load_signal_systematics(path)


# --- marginalised grid ------------------------------------------------------


def test_unvaried_template_is_the_nominal_one() -> None:
    window = _window()
    np.testing.assert_allclose(
        varied_signal_template(window), window.stacked("signal_template")
    )


def test_fixed_response_gives_the_nominal_limit() -> None:
    window = _window()
    counts = _toys(window, 20)
    nominal = rate_posterior_quantiles(
        counts,
        window.stacked("b_hat"),
        window.stacked("signal_template"),
        window.stacked("use_bin"),
        (0.5, 0.9),
    )
    grid = {"n_grid": 1000, "n_coarse": 200}
    fixed = marginal_rate_quantiles(
        counts, window, SignalSystematics(), (0.5, 0.9), **grid
    )
    np.testing.assert_allclose(fixed, nominal, rtol=1e-9)
    narrow = SignalSystematics({"a": 1e-5}, 1e-5, 1e-5)
    np.testing.assert_allclose(
        marginal_rate_quantiles(counts, window, narrow, (0.5, 0.9), **grid),
        nominal,
        rtol=1e-4,
    )


def test_efficiency_without_background_matches_the_integral() -> None:
    # No counts: L = exp(-R e S), so P(R > r) is the average of exp(-r e S)
    # over the prior of e divided by e.
    window = _window(b_levels=(1e-9, 1e-9))
    sd = 0.1
    total = window.stacked("signal_template").sum()
    limits = (1 - 8 * sd, 1 + 8 * sd)

    def average(rate: float) -> float:
        return quad(
            lambda e: norm.pdf(e, 1, sd) / e * np.exp(-rate * e * total), *limits
        )[0]

    norm_factor = average(0.0)
    expected = brentq(lambda r: average(r) / norm_factor - 0.1, 0.1 / total, 10 / total)
    counts = np.zeros(window.stacked("b_hat").shape)
    result = marginal_rate_quantiles(
        counts, window, SignalSystematics({"a": sd}), n_grid=2000
    )[0, 0]
    assert result == pytest.approx(expected, rel=1e-4)
    assert expected * total > np.log(10)


def _brute_force_limit(
    counts: np.ndarray, window: SignalWindow, systematics: SignalSystematics
) -> float:
    """R90 from a plain sum over the four parameters, independent of the grid."""
    used = window.stacked("use_bin").astype(bool)
    n, b = counts[used], window.stacked("b_hat")[used]
    unit = np.linspace(-4.5, 4.5, 31)
    prior = norm.logpdf(unit)
    rates = np.linspace(0, 12, 601)
    factors = 1 + systematics.efficiency_sd * unit
    signals = np.linspace(0, rates[-1] * factors.max(), 2001)
    log_like = []
    for x, px in zip(unit, prior, strict=True):
        for y, py in zip(unit[::3], prior[::3], strict=True):
            template = varied_signal_template(
                window, systematics.energy_scale_sd_keV * x, systematics.fwhm_sd_keV * y
            )[used]
            log_l = poisson.logpmf(n, b + signals[:, None] * template).sum(axis=1)
            log_like.append(px + py + log_l)
    marginal = logsumexp(log_like, axis=0)
    density = np.exp(marginal - marginal.max())
    weights = np.exp(prior)
    posterior = np.array(
        [np.sum(weights * np.interp(r * factors, signals, density)) for r in rates]
    )
    cdf = np.concatenate([[0], np.cumsum(0.5 * (posterior[1:] + posterior[:-1]))])
    return float(np.interp(0.9, cdf / cdf[-1], rates))


@pytest.mark.parametrize("half_masked", [False, True])
def test_marginal_grid_matches_brute_force(half_masked: bool) -> None:
    use_bin = EDGES[:-1] < MASS if half_masked else None
    window = _window(use_bin)
    counts = _toys(window, 3)
    limits = marginal_rate_quantiles(counts, window, TYPICAL)[:, 0]
    expected = [_brute_force_limit(c, window, TYPICAL) for c in counts]
    np.testing.assert_allclose(limits, expected, rtol=5e-3)


def test_marginal_grid_does_not_depend_on_the_chunks() -> None:
    window = _window()
    counts = _toys(window, 12)
    together = marginal_rate_quantiles(counts, window, TYPICAL)
    split = marginal_rate_quantiles(counts, window, TYPICAL, memory_bytes=1e5)
    np.testing.assert_allclose(split, together, rtol=1e-10)


def test_too_large_efficiency_uncertainty_is_rejected() -> None:
    window = _window()
    with pytest.raises(ValueError, match="too large for the quadrature"):
        marginal_rate_quantiles(_toys(window, 1), window, SignalSystematics({"a": 0.4}))


def test_expected_limits_use_the_same_toys() -> None:
    edges = np.arange(400.0, 601.0)
    level = np.full(len(edges) - 1, 5.0)
    background = BackgroundPrediction(
        "A", edges, level.astype(np.int64), level, level > 0, True, {}
    )
    detector = {"usability": "on", "expo": 5.0, "a": 1.0, "b": 0.003}
    detector |= {"a_unc": 0.0, "b_unc": 0.0, "ab_corr": 0.0}
    options: dict[str, Any] = {
        "eres_dict": {"p03": {"r000": {"D1": detector}}},
        "groups_dict": {"A": {"D1": "all"}},
        "group_efficiencies": {
            "A": GroupEfficiency(
                np.array([200.0, 900.0]), np.full(2, 0.9), np.zeros(2), np.full(2, 5.0)
            )
        },
        "n_toys": 10,
        "n_bootstrap": 0,
    }
    nominal = expected_limits((500.0,), {"A": background}, **options)
    fixed = expected_limits(
        (500.0,), {"A": background}, systematics=SignalSystematics(), **options
    )
    marginal = expected_limits(
        (500.0,), {"A": background}, systematics=TYPICAL, **options
    )
    np.testing.assert_allclose(fixed.per_toy["r90"], nominal.per_toy["r90"], rtol=1e-3)
    assert not np.allclose(marginal.per_toy["r90"], nominal.per_toy["r90"], rtol=1e-3)
    assert nominal.settings["interpretation"] == CONDITIONAL_LABEL
    assert nominal.settings["systematics"] is None
    assert marginal.settings["interpretation"] == MARGINAL_LABEL
    assert marginal.settings["systematics"] == TYPICAL.record()


# --- Stan model -------------------------------------------------------------


def _stan_lp(model: Any, data: Mapping[str, Any], *values: float) -> float:
    names = ("R", "z_efficiency", "z_scale", "z_fwhm")
    parameters = dict(zip(names, values, strict=True))
    frame = model.log_prob(parameters, data, jacobian=False, sig_figs=16)
    return float(frame["lp__"].iloc[0])


def test_stan_density_matches_numpy(systematics_model: Any) -> None:
    use_bin = np.ones(len(EDGES) - 1, dtype=bool)
    use_bin[9:11] = False
    window = _window(use_bin)
    counts = _toys(window, 1)[0]
    data = build_systematics_stan_data(window.with_counts(counts), 50.0, TYPICAL)
    used = window.stacked("use_bin")

    def log_density(rate: float, *z: float) -> float:
        template = varied_signal_template(window, 0.3 * z[1], 0.1 * z[2])
        expected = window.stacked("b_hat") + rate * (1 + 0.04 * z[0]) * template
        return float(
            poisson.logpmf(counts, expected)[used].sum() - 0.5 * np.sum(np.square(z))
        )

    reference = (0.5, 0.0, 0.0, 0.0)
    for point in ((3.0, 0.0, 0.0, 0.0), (2.0, 1.5, -2.0, 1.0), (4.0, -1.0, 2.5, -2.0)):
        # Sampling statements drop constants, so compare differences.
        assert _stan_lp(systematics_model, data, *point) - _stan_lp(
            systematics_model, data, *reference
        ) == pytest.approx(log_density(*point) - log_density(*reference), rel=1e-8)


def test_stan_density_reduces_to_the_nominal_model(
    systematics_model: Any, signal_model: Any
) -> None:
    window = _window()
    window = window.with_counts(_toys(window, 1)[0])
    fixed = build_systematics_stan_data(window, 50.0, SignalSystematics())
    nominal = build_signal_stan_data(window, 50.0)

    def nominal_lp(rate: float) -> float:
        frame = signal_model.log_prob({"R": rate}, nominal, jacobian=False, sig_figs=16)
        return float(frame["lp__"].iloc[0])

    # The nuisance parameters are at one value, and their effect is zero.
    ours = [_stan_lp(systematics_model, fixed, r, 1.0, 1.0, 1.0) for r in (3.0, 0.5)]
    assert ours[0] - ours[1] == pytest.approx(nominal_lp(3.0) - nominal_lp(0.5))


def test_stan_limits_match_the_marginal_grid(
    systematics_model: Any, tmp_path: Path
) -> None:
    window = _window()
    counts = _toys(window, 3, seed=8)
    # Wide priors, so that the nominal limit would fail the comparison.
    wide = SignalSystematics({"active_volume": 0.1}, 0.6, 0.3)
    table = stan_limits(
        window,
        counts,
        [0, 1, 2],
        systematics_model,
        base_seed=3,
        adapt_delta=0.99,
        temporary_root=tmp_path,
        systematics=wide,
    )
    assert table["passed"].all()
    mcse = table["r90_stan_mcse"].to_numpy()
    stan = table["r90_stan"].to_numpy()
    marginal = marginal_rate_quantiles(counts, window, wide)[:, 0]
    assert np.all(np.abs(stan - marginal) <= STAN_GRID_AGREEMENT_MCSE * mcse)
    nominal = marginal_rate_quantiles(counts, window, SignalSystematics())[:, 0]
    assert np.any(np.abs(stan - nominal) > STAN_GRID_AGREEMENT_MCSE * mcse)
