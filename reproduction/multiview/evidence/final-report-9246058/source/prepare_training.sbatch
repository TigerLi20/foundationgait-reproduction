#!/usr/bin/env bash
#SBATCH --job-name=mv-casiab-data
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=mv-data-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=1
python reproduction/multiview/prepare_training.py --work "$REPRO_WORK"
