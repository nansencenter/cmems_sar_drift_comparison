#!/bin/bash
#SBATCH --job-name=sar_drift_eval
#SBATCH --account=XXX               # CHECK: your project
#SBATCH --nodes=1                   # the workers are processes of one Python job: keep them on one node
#SBATCH --ntasks=21                  # --ntasks x --cpus-per-task = number of workers (processed in parallel);
#SBATCH --cpus-per-task=1           # e.g. --ntasks=21 --cpus-per-task=1 works as well. Python starts the workers itself
#SBATCH --mem-per-cpu=3G            # about 1 GB per worker for a 1212 x 1332 grid; the rest is margin
#SBATCH --time=2:00:00
#SBATCH --output=logs/sar_eval_%j.out

# Submit with:
#   sbatch eval_cmems_sar_drift.sh [arguments and options for eval_cmems_sar_drift.py]
# Do
#   ./eval_cmems_sar_drift.sh --help
# to see the different arguments and options

set -euo pipefail

source XXX.src
# RUN_COMMAND is set in the .src file - eg apptainer exec SIF to run inside the container SIF
# (it can be empty to run in the current environment)
$RUN_COMMAND ./eval_cmems_sar_drift.py "$@"
