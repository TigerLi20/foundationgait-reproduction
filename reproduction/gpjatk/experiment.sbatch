#!/usr/bin/env bash
#SBATCH --job-name=gpjatk-fusion
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=gpjatk-fusion-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python -u reproduction/gpjatk/gpu_status.py
python -u reproduction/gpjatk/experiment.py --work "$REPRO_WORK" --mode zeroshot
python -u reproduction/gpjatk/experiment.py --work "$REPRO_WORK" --mode zeroshot013
