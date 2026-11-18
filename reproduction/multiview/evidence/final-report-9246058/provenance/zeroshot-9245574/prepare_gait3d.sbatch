#!/usr/bin/env bash
#SBATCH --job-name=mv-gait3d-data
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=mv-gait3d-data-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=1
mkdir -p "$REPRO_WORK/multiview/manifests"
python reproduction/multiview/prepare_gait3d.py --work "$REPRO_WORK"
