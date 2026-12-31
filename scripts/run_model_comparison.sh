#!/bin/bash
# Background fits with and without the linear continuum, one group per task.
#
#   sbatch scripts/run_model_comparison.sh [--overwrite]
#
# Array index -> group, in the order of groups_dict.yaml (5 groups). A group
# already done is not refitted, so a task that failed can be submitted again
# (e.g. --array=2). When all tasks are done, on a login node:
#   PYTHONPATH=src pixi run python3 scripts/model_comparison_fits.py merge \
#     --config configs/nersc.yaml
#
# 4 fits x 4 chains run at the same time: 16 physical cores = 32 CPUs.
# Submit from the repository root: the SLURM log goes to _out/, which must
# exist.
#
#SBATCH --job-name=model_comparison
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --constraint=cpu
#SBATCH --time=06:00:00
#SBATCH --account=m2676
#SBATCH --mem=56G
#SBATCH --array=0-4
#SBATCH --output=_out/slurm-%x-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck source=/dev/null
source setup_env.sh
PYTHONPATH=src pixi run python3 scripts/model_comparison_fits.py fit \
  --config configs/nersc.yaml \
  --task "${SLURM_ARRAY_TASK_ID:?run as a job array}" \
  "$@"
