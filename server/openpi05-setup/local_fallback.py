from email.parser import BytesHeaderParser
from importlib.metadata import version, PackageNotFoundError
import os
from pathlib import Path
import sys
import tomllib

from packaging.tags import parse_tag, sys_tags

base = Path(__file__).resolve().parent
cache = base / "uv-cache/archive-v0"
target = base.parent / "openpi05/.venv312/lib/python3.12/site-packages"
assert target.is_dir()
valid = set(sys_tags())
pins = {}
for item in tomllib.loads((base / "upstream-uv.lock").read_text())["package"]:
    pins.setdefault(item["name"], set()).add(item["version"])

exclude = {"torch", "torchvision", "torchaudio", "triton", "opencv-python", "opencv-contrib-python",
           "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
           "nvidia-cufft-cu12", "nvidia-curand-cu12", "nvidia-cusolver-cu12",
           "nvidia-cusparse-cu12", "nvidia-nccl-cu12", "nvidia-nvjitlink-cu12",
           "nvidia-cuda-cupti-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-cusparselt-cu12",
           "nvidia-nvtx-cu12", "nvidia-cufile-cu12"}
wheels = {}
for metadata in cache.glob("*/*.dist-info/METADATA"):
    with metadata.open("rb") as stream:
        msg = BytesHeaderParser().parse(stream)
    name = msg["Name"].lower().replace("_", "-")
    if name in exclude or msg["Version"] not in pins.get(name, ()):
        continue
    tags = set.union(*(set(parse_tag(line[5:])) for line in (metadata.parent / "WHEEL").read_text().splitlines()
                       if line.startswith("Tag: ")))
    if not valid & tags:
        continue
    unless = wheels.get(name)
    if unless is None or msg["Version"] < unless[0]:
        wheels[name] = (msg["Version"], metadata.parent.parent)

for name, (selected, path) in sorted(wheels.items()):
    for src in path.rglob("*"):
        dst = target / src.relative_to(path)
        if src.is_dir():
            dst.mkdir(exist_ok=True, parents=True)
        elif not dst.exists():
            dst.parent.mkdir(exist_ok=True, parents=True)
            os.link(src, dst)

repo = base.parent / "openpi05"
(target / "openpi-local.pth").write_text("\n".join(map(str, [
    repo / "src", repo / "packages/openpi-client/src", base / "lerobot-local"
])) + "\n")
must = "jax jaxlib scipy numpy flax orbax-checkpoint transformers optax tensorstore pillow sentencepiece chex tyro tqdm-loggable websockets msgpack torch jax-cuda12-plugin jax-cuda12-pjrt nvidia-cuda-nvcc-cu12".split()
for name in must:
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print("MISSING", name)
