#!/usr/bin/env bash
# Resume installation using pinned source trees and verified local NVIDIA wheels.
set -euo pipefail
: "${DOJO_ROOT:?set the path to the official RoboDojo tree with populated submodules}"
: "${WHEELHOUSE:?set the Isaac Sim and CUDA wheel directory}"
export PATH="/root/miniconda3/envs/RoboDojo/bin:/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export OMNI_KIT_ACCEPT_EULA=YES
export PIP_NO_CACHE_DIR=1
export PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple
export PIP_FIND_LINKS="$WHEELHOUSE"
export TMPDIR=/dev/shm
export TERM=xterm-256color
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=2.0.0
export CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4
cd "$DOJO_ROOT"
python -m pip install --no-index --find-links "$WHEELHOUSE" torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128
while [ "$(find "$WHEELHOUSE" -name 'isaacsim_*-5.1*.whl' | wc -l)" -lt 24 ]; do sleep 15; done
python -m pip install "$WHEELHOUSE"/isaacsim-5.1*.whl "$WHEELHOUSE"/isaacsim_*-5.1*.whl
python -c 'import isaacsim; print(isaacsim.__path__)'
bash scripts/install.sh --from isaaclab

python utils/update_embodiment_config_path.py
