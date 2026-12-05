#!/usr/bin/env bash
#SBATCH --job-name=ccgr-preflight
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=ccgr-preflight-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=1
python reproduction/ccgr/preflight.py --work "$REPRO_WORK" \
  --output "/users/$USER/ccgr-results/2026-12-04/preflight-$SLURM_JOB_ID"
