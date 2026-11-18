#!/usr/bin/env bash
#SBATCH --job-name=mv-report
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=mv-report-%j.out
set -euo pipefail
: "${REPRO_WORK:?OSCAR workspace required}"
cd "$REPRO_WORK/OpenGait"
source "$REPRO_WORK/env/bin/activate"
REPORT="$HOME/multiview-results/2026-11-17/${SLURM_JOB_ID}"
python reproduction/multiview/report.py --work "$REPRO_WORK" --output "$REPORT"
mkdir -p "$REPORT/source" "$REPORT/cache-manifests"
cp reproduction/multiview/*.py reproduction/multiview/*.sbatch reproduction/multiview/README.md "$REPORT/source/"
cp reproduction/foundationgait/RESULTS.md "$REPORT/previous-CASIA-B-results.md"
cp "$REPRO_WORK/multiview/features/zeroshot/manifest.json" "$REPORT/cache-manifests/zeroshot.json"
cp "$REPRO_WORK/multiview/features/zeroshot013/manifest.json" "$REPORT/cache-manifests/zeroshot013.json"
cp -r "$REPRO_WORK/multiview/provenance" "$REPORT/"
echo "$REPORT" > "$REPRO_WORK/multiview/latest-report.txt"
echo "Durable OSCAR report: $REPORT"
