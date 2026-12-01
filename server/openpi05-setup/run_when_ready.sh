#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
python="${OPENPI_PYTHON:-$base/../openpi05/.venv312/bin/python}"
export OPENPI_PYTHON="$python"
until grep -q '^CUDA preflight:' fallback-preflight.log && [[ -s upstream-checkpoint.json ]] &&
    "$python" download_modelscope_cdn.py --ready; do
    "$python" download_modelscope_cdn.py --promote-ready
    sleep 10
done
"$python" download_modelscope_cdn.py --verify-all
bash smoke.sh
