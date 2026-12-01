#!/usr/bin/env bash
set -euo pipefail
export GIT_LFS_SKIP_SMUDGE=1 UV_HTTP_TIMEOUT=150 UV_DEFAULT_INDEX=https://repo.huaweicloud.com/repository/pypi/simple UV_CONCURRENT_DOWNLOADS=6 UV_HTTP_RETRIES=12 UV_HTTP_CONNECT_TIMEOUT=30
base=/root/autodl-tmp/openpi05-setup
export UV_CACHE_DIR="$base/uv-cache"
cd /root/autodl-tmp/openpi05
python=$(cat "$base/python311.path")
test -x "$python"
test -f "$base/lerobot-local/pyproject.toml"
trap 'cp "$base/upstream-uv.lock" uv.lock; cp "$base/upstream-pyproject.toml" pyproject.toml' EXIT
cp "$base/upstream-uv.lock" uv.lock
cp "$base/upstream-pyproject.toml" pyproject.toml
sed -i 's@https://files.pythonhosted.org/packages/@https://repo.huaweicloud.com/repository/pypi/packages/@g; s@git = "https://github.com/huggingface/lerobot[^"]*"@directory = "../openpi05-setup/lerobot-local"@g' uv.lock
sed -i '/^lerobot = /c\lerobot = { path = "../openpi05-setup/lerobot-local" }' pyproject.toml
"$base/uv/bin/uv" sync --frozen --no-dev --no-python-downloads --python "$python"
