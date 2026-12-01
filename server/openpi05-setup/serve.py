import argparse
import logging
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
os.environ.setdefault("OPENPI_DATA_HOME", str(BASE / "openpi05-cache"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cuda")

import jax
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config


def main():
    parser = argparse.ArgumentParser(description="Serve the OpenPI Pi 0.5 LIBERO policy on localhost.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.info("JAX devices: %s", jax.devices())
    checkpoint = Path(os.environ["OPENPI_DATA_HOME"]) / "checkpoints" / "pi05_libero"
    policy = policy_config.create_trained_policy(config.get_config("pi05_libero"), checkpoint)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
