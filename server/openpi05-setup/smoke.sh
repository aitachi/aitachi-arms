#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
python=${OPENPI_PYTHON:-"$base/../openpi05/.venv/bin/python"}
port=${1:-8000}
"$python" -u "$base/serve.py" --port "$port" > "$base/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<240; attempt++)); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        cat "$base/server.log"
        exit 1
    fi
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; then
        timeout 600 "$python" -u "$base/smoke.py" --port "$port"
        exit
    fi
    sleep 2
done
cat "$base/server.log"
exit 1
