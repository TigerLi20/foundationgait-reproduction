#!/usr/bin/env bash
#SBATCH --job-name=gpjatk-report
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=gpjatk-report-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=1
python -u reproduction/gpjatk/report.py --work "$REPRO_WORK" \
  --output "/users/$USER/multiview-results/2026-12-04/GPJATK/final"
