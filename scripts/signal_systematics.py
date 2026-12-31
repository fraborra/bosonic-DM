# Copyright (C) 2026 Francesco Borra
#

# ruff: noqa: T201
r"""Effect of the energy scale and of the resolution on the limit on the rate.

The signal fit looks for a peak centred at the mass, with the group FWHM. If the
peak in the data is displaced or has another width, the fit recovers only part
of the signal and the quoted ``R90`` is too low. For a small signal on a fixed
background the fitted rate is a weighted sum over bins and groups, and the limit
changes by

    sum(S0 * S0 / B) / sum(S0 * S1 / B) - 1,

where ``B`` is ``B_hat``, ``S0`` the nominal template and ``S1`` the template of
the peak that is really there, with the same exposure and efficiency. The
variation is common to all groups. No fit and no toy is run, and the observed
counts are not used.

Example, from the repository root on NERSC::

    PYTHONPATH=src pixi run python3 scripts/signal_systematics.py \
        --config configs/nersc.yaml --output data/v7/systematics/signal.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bosonic_dm.config import load_analysis_config
from bosonic_dm.fitting.signal_models import SIGNAL_MODELS
from bosonic_dm.fitting.signal_template import (
    SignalWindow,
    build_signal_window,
    gaussian_bin_probabilities,
)
from bosonic_dm.pipeline.sensitivity import load_signal_inputs, parse_masses
from bosonic_dm.yaml_io import write_yaml

FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))
ABSORPTION = "absorption"


def varied_template(
    window: SignalWindow, shift_keV: float = 0.0, fwhm_shift_keV: float = 0.0
) -> np.ndarray:
    """Template of a displaced or wider peak, shape ``(groups, bins)``.

    Exposure and efficiency are those of the nominal template, so only the
    position and the width of the peak change.
    """
    return np.vstack(
        [
            group.exposure_kg_yr
            * group.efficiency
            * gaussian_bin_probabilities(
                window.bin_edges,
                group.centroid_keV + shift_keV,
                (group.fwhm_keV + fwhm_shift_keV) * FWHM_TO_SIGMA,
            )
            for group in window.groups.values()
        ]
    )


def limit_change(
    nominal: np.ndarray, true: np.ndarray, b_hat: np.ndarray, use_bin: np.ndarray
) -> float:
    """Relative change of the limit when ``true`` is fitted with ``nominal``."""
    used = use_bin.astype(bool)
    weight = nominal[used] / b_hat[used]
    return float(np.sum(weight * nominal[used]) / np.sum(weight * true[used]) - 1)


def window_changes(
    window: SignalWindow, shift_keV: float, fwhm_shift_keV: float
) -> dict[str, float]:
    """Change of the limit, in percent, for the four variations of one mass."""
    nominal = window.stacked("signal_template")
    b_hat, use_bin = window.stacked("b_hat"), window.stacked("use_bin")
    variations = {
        "scale_up": {"shift_keV": shift_keV},
        "scale_down": {"shift_keV": -shift_keV},
        "fwhm_up": {"fwhm_shift_keV": fwhm_shift_keV},
        "fwhm_down": {"fwhm_shift_keV": -fwhm_shift_keV},
    }
    return {
        name: 100
        * limit_change(nominal, varied_template(window, **variation), b_hat, use_bin)
        for name, variation in variations.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Compute the changes at every mass, print them and write a YAML record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="Analysis YAML.")
    parser.add_argument(
        "--signal-model",
        nargs="+",
        choices=[*sorted(SIGNAL_MODELS), ABSORPTION],
        default=sorted(SIGNAL_MODELS),
        help="Candidates; 'absorption' uses the absorption efficiency alone.",
    )
    parser.add_argument(
        "--masses", type=parse_masses, default=parse_masses("150,200,400,500,800,1000")
    )
    parser.add_argument("--shift", type=float, default=0.3, help="Energy scale [keV].")
    parser.add_argument("--fwhm-shift", type=float, default=0.1, help="FWHM [keV].")
    parser.add_argument("--half-width", type=float, default=12.5, help="[keV]")
    parser.add_argument("--output", type=Path, help="YAML record (optional).")
    args = parser.parse_args(argv)
    config = load_analysis_config(args.config)

    print(f"data root: {config.paths.data_root}")
    print(f"change of R90 in %, energy scale {args.shift:g} keV, ", end="")
    print(f"FWHM {args.fwhm_shift:g} keV")
    print(f"{'':14s}{'mass':>6s}{'E up':>8s}{'E down':>8s}{'FWHM up':>9s}", end="")
    print(f"{'FWHM down':>11s}")
    changes: dict[str, dict[float, dict[str, float]]] = {}
    fwhm_errors: dict[str, float] = {}
    for model in args.signal_model:
        inputs = load_signal_inputs(
            config, signal_model=None if model == ABSORPTION else model
        )
        changes[model] = {}
        for mass in args.masses:
            window = build_signal_window(
                float(mass),
                inputs.backgrounds,
                half_width_keV=args.half_width,
                **inputs.window_options,
            )
            row = window_changes(window, args.shift, args.fwhm_shift)
            changes[model][float(mass)] = row
            print(
                f"{model:14s}{mass:6.0f}"
                f"{row['scale_up']:+8.2f}{row['scale_down']:+8.2f}"
                f"{row['fwhm_up']:+9.2f}{row['fwhm_down']:+11.2f}"
            )
            for name, group in window.groups.items():
                fwhm_errors[name] = max(fwhm_errors.get(name, 0.0), group.fwhm_unc_keV)

    rows = [row for model in changes.values() for row in model.values()]
    scale = [row[name] for row in rows for name in ("scale_up", "scale_down")]
    wider = [row["fwhm_up"] for row in rows]
    worst = max(fwhm_errors, key=fwhm_errors.get)
    print(f"\nenergy scale:  {min(scale):.1f} to {max(scale):.1f} %")
    print(f"wider peak:    {min(wider):.1f} to {max(wider):.1f} %")
    print(f"largest error of a group FWHM: {fwhm_errors[worst]:.3f} keV ({worst})")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(
            {
                "config": str(args.config),
                "data_root": str(config.paths.data_root),
                "energy_scale_shift_keV": args.shift,
                "fwhm_shift_keV": args.fwhm_shift,
                "half_width_keV": args.half_width,
                "change_percent": {
                    model: {f"{mass:g}": row for mass, row in by_mass.items()}
                    for model, by_mass in changes.items()
                },
                "energy_scale_range_percent": [min(scale), max(scale)],
                "wider_peak_range_percent": [min(wider), max(wider)],
                "fwhm_error_max_keV": fwhm_errors,
            },
            args.output,
        )
        print(f"written: {args.output}")


if __name__ == "__main__":
    main()
