#!/usr/bin/env bash
#SBATCH --job-name=mv-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=mv-extract-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
: "${MODE:?zeroshot or zeroshot013 required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
torchrun --standalone --nnodes=1 --nproc_per_node=1 reproduction/multiview/extract.py --work "$REPRO_WORK" --mode "$MODE"
