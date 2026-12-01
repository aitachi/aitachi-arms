#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
for ((attempt=0; attempt<120; attempt++)); do
    if [[ -s python311.path ]] && read -r python < python311.path && test -x "$python"; then
        break
    fi
    for candidate in "$base/python311-standalone/bin/python3.11" "$base/conda311/bin/python"; do
        if [[ -x "$candidate" ]] && "$candidate" -c 'import sqlite3, ssl, venv; import sys; assert sys.version_info[:2] == (3, 11)' 2>/dev/null; then
            printf '%s\n' "$candidate" > python311.path
            break 2
        fi
    done
    sleep 3
done
bash install.sh
"$base/../openpi05/.venv/bin/python" -V
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "$base/../openpi05/.venv/bin/python" - <<'PY'
import jax
import jax.numpy as jnp
from openpi.training import config

assert config.get_config("pi05_libero").model.pi05
assert jax.default_backend() in ("gpu", "cuda")
value = float((jnp.arange(1024, dtype=jnp.float32)**2).sum().block_until_ready())
print(f"CUDA preflight: jax={jax.__version__}, devices={jax.devices()}, sum={value}", flush=True)
PY
