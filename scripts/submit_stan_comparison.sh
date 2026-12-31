#!/bin/bash
# Stan versus grid-posterior limits on the same toys, as a SLURM job array.
#
# Compile the model once before submitting (the jobs would otherwise race):
#   PYTHONPATH=src pixi run python3 -c "from cmdstanpy import CmdStanModel; from bosonic_dm.fitting.signal_fit import SIGNAL_STAN_FILE; CmdStanModel(stan_file=str(SIGNAL_STAN_FILE))"
#
# Standard limits (absorption + dark Compton; same for dark-photon), as an array
# that splits the masses across the tasks. Saved toys are skipped, so a stopped
# array is resumed with the same command:
#   sbatch --array=0-39 --time=12:00:00 scripts/submit_stan_comparison.sh \
#     --config configs/nersc_scratch.yaml --signal-model alp \
#     --masses standard --n-toys 1000 --adapt-delta 0.99 \
#     --grid-per-toy data/v7/sensitivity/alp/limits_per_toy.parquet \
#     --outdir data/v7/sensitivity/stan_alp
#
# Then, after all tasks end, the comparison and expected_limits.parquet
# (refused if a mass or a toy is missing):
#   sbatch --time=00:30:00 scripts/submit_stan_comparison.sh --compare-only \
#     --config configs/nersc_scratch.yaml --signal-model alp \
#     --masses standard --n-toys 1000 --adapt-delta 0.99 \
#     --outdir data/v7/sensitivity/stan_alp
#
# With the signal systematics (stan/signal_systematics.stan; compile it first, as
# above, with SIGNAL_SYSTEMATICS_STAN_FILE), in its own directory:
#   sbatch --array=0-39 --time=12:00:00 scripts/submit_stan_comparison.sh \
#     --config configs/nersc_scratch.yaml --signal-model alp \
#     --systematics configs/signal_systematics.yaml \
#     --masses standard --n-toys 1000 \
#     --outdir data/v7/sensitivity/stan_alp_syst
#
# Do not update the code while tasks are queued or running.
#
# Every Stan fit writes and deletes CmdStan CSVs under paths.temporary_root of
# the config: point it at $SCRATCH, not at the home directory, which slowed the
# fits down by up to 10x (2026-11-23).
#
# Submit from the repository root: the SLURM log goes to _out/, which must
# exist (it is kept in git by _out/.gitkeep).
#
#SBATCH --job-name=stan_check
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=cpu
#SBATCH --time=04:00:00
#SBATCH --account=m2676
#SBATCH --mem=8G
#SBATCH --output=_out/slurm-%x-%A_%a.out

set -euo pipefail

# sbatch runs the job from the submission directory: submit from the repo root.
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck source=/dev/null
source setup_env.sh
PYTHONPATH=src pixi run python3 scripts/stan_grid_comparison.py "$@"
