#!/usr/bin/env bash
#SBATCH --job-name=mv-gaitbase
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=mv-gaitbase-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
: "${DATASET:?CASIA-B or Gait3D required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python reproduction/multiview/benchmark_gaitbase.py --work "$REPRO_WORK" --dataset "$DATASET"
