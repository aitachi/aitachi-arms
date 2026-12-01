#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../openpi05/.venv312/bin/python
echo "GPU training settings trial started at $(date -Is)"
selected=original-extended-b4
if ! "$python" -u piper_openpi.py --run "$selected" --mode original --init-run original --init-step 199 --steps 600 --batch-size 4; then
    echo "Retrying the extended training with microbatch 2 at $(date -Is)"
    selected=original-extended-b2
    "$python" -u piper_openpi.py --run "$selected" --mode original --init-run original --init-step 199 --steps 600 --batch-size 2
fi
echo "$selected" > extended-run.txt
"$python" -u piper_openpi.py --run "$selected" --evaluate 599
