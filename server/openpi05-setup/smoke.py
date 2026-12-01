import argparse
import time
from urllib.request import urlopen

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect


def main():
    parser = argparse.ArgumentParser(description="Smoke-test OpenPI Pi 0.5 LIBERO inference.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with urlopen(f"http://127.0.0.1:{args.port}/healthz", timeout=5) as response:
        assert response.status == 200 and response.read() == b"OK\n"
    print("Health check: HTTP 200", flush=True)
    rng = np.random.default_rng(2026)
    observation = {
        "observation/state": np.zeros(8, dtype=np.float32),
        "observation/image": rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "pick up the black bowl and place it on the plate",
    }
    packer = msgpack_numpy.Packer()
    with connect(f"ws://127.0.0.1:{args.port}", compression=None, max_size=None, ping_interval=None) as ws:
        msgpack_numpy.unpackb(ws.recv(timeout=10))
        for index in range(1, 3):
            started = time.perf_counter()
            ws.send(packer.pack(observation))
            response = ws.recv(timeout=420)
            if isinstance(response, str):
                raise RuntimeError(response)
            result = msgpack_numpy.unpackb(response)
            actions = result["actions"]
            elapsed = time.perf_counter() - started
            assert actions.shape == (10, 7), actions.shape
            assert np.isfinite(actions).all(), actions
            assert np.any(actions != 0), actions
            print(f"Inference {index}: actions={actions.shape} dtype={actions.dtype} "
                  f"finite=True roundtrip={elapsed:.3f}s "
                  f"server_infer={result['server_timing']['infer_ms']:.1f}ms", flush=True)
    print("SMOKE PASS", flush=True)


if __name__ == "__main__":
    main()
