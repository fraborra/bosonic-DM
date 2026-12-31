#!/bin/bash
# Absorption-test background refits as a SLURM job array on NERSC.
#
#   sbatch scripts/run_absorption.sh --limits <expected_limits.parquet>
#
# Array index -> fit (see task_job in scripts/absorption_test.py): with the
# 3 masses below and 5 groups, tasks 0-14 are the injected fits (mass-major)
# and 15-19 the null fits. Change --array if the masses or groups change.
# Extra arguments go to `absorption_test.py fit` (e.g. --inject-factor 2).
# Then, on a login node:
#   PYTHONPATH=src pixi run python3 scripts/absorption_test.py compare \
#     --config configs/nersc.yaml --masses 400 565 920
#
# Same resources as scripts/run_bkg.sh. Submit from the repository root: the
# SLURM log goes to _out/, which must exist.
#
#SBATCH --job-name=absorption
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=cpu
#SBATCH --time=01:40:00
#SBATCH --account=m2676
#SBATCH --mem-per-cpu=1G
#SBATCH --array=0-19
#SBATCH --output=_out/slurm-%x-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck source=/dev/null
source setup_env.sh
PYTHONPATH=src pixi run python3 scripts/absorption_test.py fit \
  --config configs/nersc.yaml \
  --task "${SLURM_ARRAY_TASK_ID:?run as a job array}" \
  --masses 400 565 920 \
  --inject-factor 3 \
  "$@"
