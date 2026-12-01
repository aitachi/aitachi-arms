#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=../openpi05/.venv312/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
until grep -q '^SMOKE PASS' ../openpi05-setup/smoke.log; do sleep 10; done
sleep 3
"$python" -u piper_openpi.py --run original --mode original --steps 200
"$python" -u piper_openpi.py --run original --evaluate 199
"$python" -u piper_openpi.py --run augmented --mode augmented --steps 200
"$python" -u piper_openpi.py --run augmented --evaluate 199
"$python" -u offline_experiment.py
