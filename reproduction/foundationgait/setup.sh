#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${REPRO_ENV:?Set REPRO_ENV to an environment directory in OSCAR project/scratch storage}"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Use Python 3.10, 3.11, or 3.12"'
"$PYTHON" -m venv "$REPRO_ENV"
source "$REPRO_ENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r reproduction/foundationgait/requirements.txt
python -m pip check
PYTHONPATH=opengait python -c 'from modeling import models; assert hasattr(models, "FoundationGait_Scaling_Finetune"); assert hasattr(models, "FoundationGait_Scaling")'
python -m pip freeze > "$REPRO_ENV/requirements.resolved.txt"
