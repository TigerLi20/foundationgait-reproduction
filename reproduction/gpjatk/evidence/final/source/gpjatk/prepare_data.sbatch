#!/usr/bin/env bash
#SBATCH --job-name=gpjatk-prepare
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=gpjatk-prepare-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=1
if [[ "${REUSE_EXTRACTED:-0}" == 1 ]]; then
  python -u reproduction/gpjatk/prepare_data.py --work "$REPRO_WORK" --workers 4 --reuse-extracted
else
  python -u reproduction/gpjatk/prepare_data.py --work "$REPRO_WORK" --workers 4
fi
