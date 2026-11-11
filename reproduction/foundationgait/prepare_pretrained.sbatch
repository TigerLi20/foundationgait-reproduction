#!/usr/bin/env bash
#SBATCH --job-name=foundationgait-pretrained
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=foundationgait-pretrained-%j.out
set -euo pipefail
: "${REPRO_ROOT:?Repository path required}"
: "${REPRO_ENV:?Environment path required}"
: "${REPRO_WORK:?Experiment directory required}"
cd "$REPRO_ROOT"
source "$REPRO_ENV/bin/activate"
python reproduction/foundationgait/prepare.py download --checkpoints "$REPRO_WORK/checkpoints"
for dataset in CASIA-B Gait3D; do
    python reproduction/foundationgait/prepare.py configure --dataset "$dataset" \
        --data "$REPRO_WORK/data/$dataset-pkl" --checkpoints "$REPRO_WORK/checkpoints" \
        --output "$REPRO_WORK/configs/$dataset"
done
