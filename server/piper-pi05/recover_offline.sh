#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../openpi05/.venv312/bin/python
"$python" -u - <<'PY'
from pathlib import Path
import json
from piper_openpi import BASE, experiment_config, read_sources
from offline_experiment import train_residual
selection=json.loads(Path("final-lora-selection.json").read_text())
winner=selection["selected"]
step=selection["candidates"][winner]["checkpoint_number"]
holdout=read_sources()[-1]
cfg=experiment_config(winner,holdout,step+1,23)
root=BASE/"rlt"/winner/str(step)
train_residual(cfg,root,holdout,23)
PY
"$python" -u piper_openpi.py --run base --evaluate-base
