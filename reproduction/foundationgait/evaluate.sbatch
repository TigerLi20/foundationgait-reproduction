#!/usr/bin/env bash
#SBATCH --job-name=foundationgait-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=foundationgait-%j.out
set -euo pipefail
: "${REPRO_ROOT:?Repository absolute path required}"
: "${REPRO_ENV:?Python environment absolute path required}"
: "${REPRO_WORK:?Experiment directory absolute path required}"
: "${REPRO_DATA:?Processed silhouettes path required}"
cd "$REPRO_ROOT"
source "$REPRO_ENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
MODE="${MODE:-zeroshot}"
DATASET="${DATASET:-CASIA-B}"
CONFIG_DIR="${CONFIG_DIR:-$REPRO_WORK/configs/$DATASET}"
case "$MODE" in finetuned|zeroshot|zeroshot013) ;; *) echo 'Invalid MODE' >&2; exit 1;; esac
RUN="$REPRO_WORK/runs/${DATASET}-${MODE}-${SLURM_JOB_ID:-manual}"
mkdir -p "$RUN"
cp "$CONFIG_DIR/$MODE.yaml" "$RUN/config.yaml"
git rev-parse HEAD > "$RUN/commit.txt"
git diff --binary HEAD > "$RUN/working-tree.patch"
git status --short > "$RUN/git-status.txt"
tar -czf "$RUN/source.tar.gz" opengait configs "datasets/$DATASET/$DATASET.json" reproduction
cp "$REPRO_WORK/checkpoints/manifest.json" "$RUN/checkpoints.json"
python -m pip freeze > "$RUN/packages.txt"
nvidia-smi > "$RUN/gpu.txt"
python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 1; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())' | tee "$RUN/runtime.txt"
python reproduction/foundationgait/check_model.py --config "$RUN/config.yaml" | tee "$RUN/model-check.txt"
reference_args=()
if [[ -n "${CASIAB_REFERENCE:-}" ]]; then
    reference_args=(--reference "$CASIAB_REFERENCE")
    cp "$CASIAB_REFERENCE" "$RUN/data-reference.json"
fi
if [[ -f "$REPRO_WORK/$DATASET-source.json" ]]; then cp "$REPRO_WORK/$DATASET-source.json" "$RUN/data-source.json"; fi
python reproduction/foundationgait/prepare.py check-data --dataset "$DATASET" --data "$REPRO_DATA" \
    "${reference_args[@]}" --output "$RUN/dataset.json"
torchrun --standalone --nnodes=1 --nproc_per_node=1 opengait/main.py \
    --cfgs "$RUN/config.yaml" --phase test --log_to_file 2>&1 | tee "$RUN/evaluation.log"
python reproduction/foundationgait/prepare.py report --dataset "$DATASET" --mode "$MODE" \
    --log "$RUN/evaluation.log" --output "$RUN/result.json"
