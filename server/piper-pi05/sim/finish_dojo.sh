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
export SETUPTOOLS_SCM_PRETEND_VERSION=2.0.0
export CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4
cd "$DOJO_ROOT"
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
python -c 'import isaacsim; print(isaacsim.__path__)'
bash scripts/install.sh --from isaaclab

