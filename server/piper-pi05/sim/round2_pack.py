"""Archive validated per-seed traces for the report; exclude temporary caches and sockets."""
from pathlib import Path
import gzip,json,tarfile,shutil,sys,hashlib
root=Path(__file__).resolve().parent/"round2"
names={e+"-"+p:100 for e in ("mujoco","sapien") for p in ("ik","base","lora","rl","old-lora","old-rl","local-rl")}
for p in ("base","old-lora","old-rl"):names["mujoco-"+p]=132
names.update({"mujoco-grip-control":32,"online":48,"local-online":48,"success-replay":32,"local-success-replay":32})
with tarfile.open(root/"evidence.tgz.part","w:gz",compresslevel=1) as tar:
    for name,n in names.items():
        path=root/(name+".jsonl")
        with path.open() as f: ids=[json.loads(l)["seed"] for l in f]
        assert len(set(ids))==len(ids)==n,(path,len(ids),n)
        target=path.with_suffix(".jsonl.gz")
        with path.open("rb") as src,gzip.open(target,"wb",compresslevel=6) as dst:shutil.copyfileobj(src,dst)
        tar.add(target,arcname=target.name)
    for pattern in ("*.json","gpu.csv","queue.log","local-queue.log"):
        for path in root.glob(pattern):tar.add(path,arcname=path.name)
(root/"evidence.tgz.part").replace(root/"evidence.tgz")
print('complete',sum(names.values()),flush=True)
