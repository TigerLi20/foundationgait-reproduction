#!/usr/bin/env bash
#SBATCH --job-name=gpjatk-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=gpjatk-extract-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python -u reproduction/gpjatk/gpu_status.py
if [[ "${PILOT:-0}" == 1 ]]; then
  python -u reproduction/gpjatk/check_experiment.py
  torchrun --standalone --nnodes=1 --nproc_per_node=1 reproduction/gpjatk/extract.py --work "$REPRO_WORK" --mode zeroshot --pilot
  torchrun --standalone --nnodes=1 --nproc_per_node=1 reproduction/gpjatk/extract.py --work "$REPRO_WORK" --mode zeroshot013 --pilot
else
  torchrun --standalone --nnodes=1 --nproc_per_node=1 reproduction/gpjatk/extract.py --work "$REPRO_WORK" --mode zeroshot
  torchrun --standalone --nnodes=1 --nproc_per_node=1 reproduction/gpjatk/extract.py --work "$REPRO_WORK" --mode zeroshot013
fi
