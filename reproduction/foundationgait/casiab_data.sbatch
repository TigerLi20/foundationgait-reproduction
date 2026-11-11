#!/usr/bin/env bash
#SBATCH --job-name=casiab-data
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=casiab-data-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR experiment directory required}"
: "${REPRO_ROOT:?Repository path required}"
: "${REPRO_ENV:?Environment path required}"
cd "$REPRO_ROOT"
source "$REPRO_ENV/bin/activate"
export DATASET=CASIA-B
# Tiny PNG files are expensive on shared storage. Use temporary storage on the
# allocated OSCAR compute node, then retain only the archive and processed PKLs.
raw_tmp="$(mktemp -d /tmp/foundationgait-casiab-${SLURM_JOB_ID:-manual}.XXXXXX)"
trap 'rm -rf -- "$raw_tmp"' EXIT
export REPRO_RAW="$raw_tmp/CASIA-B"
export REPRO_DATA="$REPRO_WORK/data/CASIA-B-pkl"
export CASIAB_REFERENCE="$REPRO_ROOT/reproduction/foundationgait/casiab_reference.json"
python reproduction/foundationgait/fetch_casiab.py --work "$REPRO_WORK" --raw-output "$REPRO_RAW" --reference "$CASIAB_REFERENCE"
bash reproduction/foundationgait/preprocess.sbatch
