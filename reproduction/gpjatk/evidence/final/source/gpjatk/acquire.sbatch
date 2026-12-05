#!/usr/bin/env bash
#SBATCH --job-name=gpjatk-acquire
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=gpjatk-acquire-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=2
python -u reproduction/gpjatk/acquire.py --work "$REPRO_WORK"
