#!/usr/bin/env bash
#SBATCH --job-name=mv-fusion
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=mv-fusion-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
: "${MODE:?zeroshot or zeroshot013 required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
RUN="$REPRO_WORK/multiview/runs/${MODE}-${SLURM_JOB_ID}"
mkdir -p "$REPRO_WORK/multiview/provenance/${MODE}-${SLURM_JOB_ID}"
EVIDENCE="$REPRO_WORK/multiview/provenance/${MODE}-${SLURM_JOB_ID}"
cp reproduction/multiview/*.py reproduction/multiview/*.sbatch "$EVIDENCE/"
git rev-parse HEAD > "$EVIDENCE/commit.txt"
python -m pip freeze > "$EVIDENCE/packages.txt"
nvidia-smi > "$EVIDENCE/gpu.txt"
python reproduction/multiview/experiment.py --work "$REPRO_WORK" --mode "$MODE"
test -f "$RUN/COMPLETE"
