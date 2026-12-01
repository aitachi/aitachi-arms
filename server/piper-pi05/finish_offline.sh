#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../openpi05/.venv312/bin/python
while ps -p 18489 -o args= | grep -q 'timeout 5400 bash train_gpu_tuned.sh'; do sleep 10; done
selection=$("$python" - <<'PY'
from pathlib import Path
import json
root = Path("checkpoints/pi05_piper_rank32")
results = {}
for run, step in (("original",199), ("augmented",199), ("original-extended-b4",599), ("original-extended-b2",599)):
    file=root/run/"holdout-metrics.json"
    if file.exists():
        results[run]=dict(json.loads(file.read_text()), checkpoint_number=step)
winner=min(results,key=lambda run:results[run]["normalized_mae"])
Path("final-lora-selection.json").write_text(json.dumps({"selected":winner,"candidates":results},indent=2)+"\n")
print(winner,results[winner]["checkpoint_number"])
PY
)
read -r winner step <<< "$selection"
"$python" -u offline_experiment.py --step "$step" --candidate "$winner"
