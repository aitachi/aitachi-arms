#!/usr/bin/env bash
set -e
base=/root/autodl-tmp/openpi05-setup
export UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/uv-cache" UV_HTTP_TIMEOUT=75
"$base/uv/bin/uv" python install 3.11.13 --no-bin
"$base/uv/bin/uv" python find --managed-python 3.11 > "$base/python311.path"
