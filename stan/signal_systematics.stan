// Copyright (C) 2026 Francesco Borra
//
// Fixed-background signal fit for one DM mass hypothesis, with the systematic
// uncertainties of the signal response marginalised.
//
// For detector group g and energy bin i,
//   counts[g, i] ~ Poisson(b_hat[g, i] + R * e * S[g, i](delta, w)),
//   S[g, i](delta, w) = signal_exposure[g]
//                       * integral over bin i of a Gaussian centred on
//                         centroid[g] + delta with FWHM fwhm[g] + w,
// with the product running only over bins with use_bin = 1. At e = 1 and
// delta = w = 0 this is signal.stan. The three nuisance parameters are common
// to all groups:
//   e     ~ normal(1, efficiency_sd), e > 0     efficiency factor
//   delta ~ normal(0, energy_scale_sd)          energy scale, keV
//   w     ~ normal(0, fwhm_sd), fwhm[g] + w > 0 resolution, keV
// They are sampled as standard normal variables (z_*), so a zero standard
// deviation fixes a parameter at its nominal value. The prior on R is uniform
// on [0, rate_upper].

data {
  int<lower=1> n_groups;
  int<lower=1> n_bins;
  vector[n_bins + 1] edges;
  array[n_groups, n_bins] int<lower=0> counts;
  array[n_groups, n_bins] int<lower=0, upper=1> use_bin;
  matrix<lower=0>[n_groups, n_bins] b_hat;
  vector<lower=0>[n_groups] signal_exposure;
  vector[n_groups] centroid;
  vector<lower=0>[n_groups] fwhm;
  real<lower=0> efficiency_sd;
  real<lower=0> energy_scale_sd;
  real<lower=0> fwhm_sd;
  real<lower=0> rate_upper;
}

transformed data {
  real fwhm_to_sigma = inv(2 * sqrt(2 * log2()));
  real z_efficiency_min = efficiency_sd > 0 ? -inv(efficiency_sd)
                          : negative_infinity();
  real z_fwhm_min = fwhm_sd > 0 ? -min(fwhm) / fwhm_sd : negative_infinity();
  int n_used = 0;
  for (i in 1:n_bins) {
    if (edges[i + 1] <= edges[i]) {
      reject("edges must increase strictly; found edges[", i + 1, "] = ",
             edges[i + 1], " <= edges[", i, "] = ", edges[i], ".");
    }
  }
  for (g in 1:n_groups) {
    if (fwhm[g] <= 0) {
      reject("fwhm must be positive; group ", g, ".");
    }
    for (i in 1:n_bins) {
      if (use_bin[g, i] == 1) {
        n_used += 1;
        if (b_hat[g, i] <= 0) {
          reject("b_hat must be positive in fitted bins; group ", g, ", bin ", i, ".");
        }
      }
    }
  }
  if (n_used == 0) {
    reject("At least one bin must enter the likelihood.");
  }
  if (rate_upper <= 0) {
    reject("rate_upper must be positive.");
  }
}

parameters {
  real<lower=0, upper=rate_upper> R;
  real<lower=z_efficiency_min> z_efficiency;
  real z_scale;
  real<lower=z_fwhm_min> z_fwhm;
}

model {
  real signal = R * (1 + efficiency_sd * z_efficiency);
  real shift = energy_scale_sd * z_scale;

  z_efficiency ~ std_normal();
  z_scale ~ std_normal();
  z_fwhm ~ std_normal();

  // Uniform prior on R on [0, rate_upper] from the declared bounds.
  for (g in 1:n_groups) {
    real sigma = (fwhm[g] + fwhm_sd * z_fwhm) * fwhm_to_sigma;
    vector[n_bins + 1] cdf = Phi((edges - centroid[g] - shift) / sigma);
    for (i in 1:n_bins) {
      if (use_bin[g, i] == 1) {
        counts[g, i] ~ poisson(b_hat[g, i]
                               + signal * signal_exposure[g]
                                 * (cdf[i + 1] - cdf[i]));
      }
    }
  }
}
