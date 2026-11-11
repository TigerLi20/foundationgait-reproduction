#!/usr/bin/env bash
#SBATCH --job-name=gait-preprocess
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=gait-preprocess-%j.out
set -euo pipefail
: "${REPRO_ROOT:?Repository path required}"
: "${REPRO_ENV:?Python environment required}"
: "${REPRO_RAW:?Path to original subject/condition/view silhouette directories required}"
: "${REPRO_DATA:?Processed silhouettes output directory required}"
: "${REPRO_WORK:?Experiment directory required}"
cd "$REPRO_ROOT"
source "$REPRO_ENV/bin/activate"
mkdir -p "$REPRO_WORK"
export OMP_NUM_THREADS=1
python datasets/pretreatment.py --input_path "$REPRO_RAW" --output_path "$REPRO_DATA" \
    --n_workers "${SLURM_CPUS_PER_TASK:-4}" --log_file "$REPRO_WORK/pretreatment.log"
reference_args=()
if [[ -n "${CASIAB_REFERENCE:-}" ]]; then reference_args=(--reference "$CASIAB_REFERENCE"); fi
python reproduction/foundationgait/prepare.py check-data --dataset "${DATASET:-CASIA-B}" --data "$REPRO_DATA" \
    "${reference_args[@]}" --output "$REPRO_WORK/${DATASET:-CASIA-B}-dataset.json"
