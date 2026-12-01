#!/usr/bin/env bash
# Run from the installed PiPER project. Existing evaluation files resume by seed.
set -euo pipefail
cd "$(dirname "$0")"
py=../../openpi05/.venv312/bin/python
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
mkdir -p round2
checkpoint=/dev/shm/aitachi-round2-ckpt/pi05_piper_rank32/round2/399
persistent=../checkpoints/pi05_piper_rank32/round2/399
if [ -f "$persistent/params/_METADATA" ]; then
  checkpoint=$persistent
elif [ ! -f "$checkpoint/params/_METADATA" ]; then
  "$py" round2_lora.py >round2/lora-train.log 2>&1
fi
if [ ! -s round2/adapter.safetensors ]; then
  "$py" export_adapter.py "$checkpoint/params" round2/adapter.safetensors
fi
"$py" round2_controls.py
if [ ! -s round2/actor.pt ]; then
  "$py" round2_trial.py train >round2/mujoco-train.log 2>&1
fi
for mode in base old-lora old-rl lora rl grip-control; do
  echo "MuJoCo $mode $(date -Is)"
  "$py" round2_trial.py "$mode" >"round2/mujoco-$mode.log" 2>&1
done
"$py" round2_mechanism.py
"$py" round2_shift.py
bash round2_local.sh
"$py" round2_frames.py
export TWIN_PYTHON=/tmp/aitachi-sapien/bin/python
export TWIN_URDF="$(realpath ../benchmarks/robotwin/assets/embodiments/piper/piper.urdf)"
export VK_ICD_FILENAMES="$PWD/nvidia-icd.json"
"$py" round2_controls.py
for mode in base old-lora old-rl lora rl; do
  echo "SAPIEN $mode $(date -Is)"
  "$py" round2_trial.py "$mode" >"round2/sapien-$mode.log" 2>&1
done
echo "Complete $(date -Is)"
