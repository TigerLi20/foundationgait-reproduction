#!/usr/bin/env bash
#SBATCH --job-name=foundationgait-smoke
#SBATCH --partition=gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=foundationgait-smoke-%j.out
set -euo pipefail
: "${REPRO_ROOT:?Repository path required}"
: "${REPRO_ENV:?Environment path required}"
: "${REPRO_WORK:?Experiment directory required}"
cd "$REPRO_ROOT"
source "$REPRO_ENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
RUN="$REPRO_WORK/runs/smoke-${SLURM_JOB_ID:-manual}"
DATASET="${DATASET:-CASIA-B}"
CONFIG_DIR="${CONFIG_DIR:-$REPRO_WORK/configs/$DATASET}"
mkdir -p "$RUN"
nvidia-smi > "$RUN/gpu.txt"
python -m pip freeze > "$RUN/packages.txt"
git rev-parse HEAD > "$RUN/commit.txt"
git diff --binary HEAD > "$RUN/working-tree.patch"
tar -czf "$RUN/source.tar.gz" opengait configs "datasets/$DATASET/$DATASET.json" reproduction
cp "$REPRO_WORK/checkpoints/manifest.json" "$RUN/checkpoints.json"
python reproduction/foundationgait/make_smoke_data.py --dataset "$DATASET" --configs "$CONFIG_DIR" --output "$RUN/synthetic"
for mode in zeroshot zeroshot013; do
    python reproduction/foundationgait/check_model.py --config "$CONFIG_DIR/$mode.yaml" 2>&1 | tee "$RUN/$mode.log"
    echo 'SYNTHETIC SOFTWARE CHECK ONLY: the following retrieval scores are not benchmark accuracy.'
    torchrun --standalone --nnodes=1 --nproc_per_node=1 opengait/main.py \
        --cfgs "$RUN/synthetic/$mode.yaml" --phase test 2>&1 | tee "$RUN/$mode-ddp-synthetic.log"
done
