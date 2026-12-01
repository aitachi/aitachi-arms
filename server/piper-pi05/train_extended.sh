#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../openpi05/.venv312/bin/python
while ps -p 8198 -o stat=,args= | grep -q 'timeout 8100 bash train_offline.sh'; do sleep 10; done
"$python" -u piper_openpi.py --run original-extended --mode original --init-run original --init-step 199 --steps 600
"$python" -u piper_openpi.py --run original-extended --evaluate 599
if "$python" - <<'PY'
from pathlib import Path
import json, sys
runs=Path("checkpoints/pi05_piper_rank32")
def get(run):
    return json.loads((runs/run/"holdout-metrics.json").read_text())["normalized_mae"]
sys.exit(0 if get("original-extended") < get("original") else 1)
PY
then
    "$python" -u offline_experiment.py --step 599 --candidate original-extended --skip-base
fi
