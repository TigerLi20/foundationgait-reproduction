#!/usr/bin/env bash
#SBATCH --job-name=foundationgait-setup
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=foundationgait-setup-%j.out
set -euo pipefail
: "${REPRO_ROOT:?Repository path required}"
: "${REPRO_WORK:?Experiment directory required}"
: "${REPRO_ENV:?Environment path required}"
: "${REPRO_DATA:?Processed dataset path required}"
cd "$REPRO_ROOT"
mkdir -p "$REPRO_WORK/tools" "$REPRO_WORK/configs"
# Keep tools, caches and Python isolated from the user's shell configuration.
export UV_INSTALL_DIR="$REPRO_WORK/tools"
export UV_NO_MODIFY_PATH=1
export UV_PYTHON_INSTALL_DIR="$REPRO_WORK/python"
export UV_PYTHON_BIN_DIR="$REPRO_WORK/tools"
export UV_CACHE_DIR="$REPRO_WORK/uv-cache"
export PIP_CACHE_DIR="$REPRO_WORK/pip-cache"
curl --fail --location --silent --show-error https://astral.sh/uv/0.13.7/install.sh -o "$REPRO_WORK/tools/install-uv.sh"
sh "$REPRO_WORK/tools/install-uv.sh"
"$REPRO_WORK/tools/uv" python install 3.11
export PYTHON
PYTHON="$("$REPRO_WORK/tools/uv" python find --managed-python 3.11)"
bash reproduction/foundationgait/setup.sh
source "$REPRO_ENV/bin/activate"
bash reproduction/foundationgait/prepare_pretrained.sbatch
