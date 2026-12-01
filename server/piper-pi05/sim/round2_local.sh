#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
py=../../openpi05/.venv312/bin/python
for mode in local-train local-rl; do
  if [ "$mode" = local-train ] && [ -s round2/local-actor.pt ]; then continue; fi
  echo "$mode $(date -Is)"
  "$py" round2_trial.py "$mode" >"round2/mujoco-$mode.log" 2>&1
done
export TWIN_PYTHON=/tmp/aitachi-sapien/bin/python
export TWIN_URDF="$(realpath ../benchmarks/robotwin/assets/embodiments/piper/piper.urdf)"
export VK_ICD_FILENAMES="$PWD/nvidia-icd.json"
"$py" round2_trial.py local-rl >round2/sapien-local-rl.log 2>&1
echo "Complete $(date -Is)"
