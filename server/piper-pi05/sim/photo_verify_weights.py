"""Verify the calibrated adapter and frozen tensors with bounded-memory checkpoint reads."""
import hashlib,json,os,math
from pathlib import Path
import numpy as np
import tensorstore as ts
from safetensors.numpy import load_file
here=Path(__file__).resolve().parent
r=here/os.environ["PIPER_RUN_DIR"]
def store(path):
    return ts.KvStore.open(dict(driver="ocdbt",base=path.resolve().as_uri()+"/")).result()
old=store(here.parent/"checkpoints/pi05_piper_rank32/round2/399/params")
new=store(Path("/dev/shm/aitachi-r3/pi05_piper_rank32/photo50-aug/299/params"))
def variables(kv):
    return {k.decode().split("/")[0] for k in kv.list().result() if k.endswith(b"/.zarray")}
keys=variables(new)
assert keys==variables(old)
adapters=load_file(str(r/"aug.safetensors"))
digests={}
for path in sorted(keys):
    spec=dict(driver="zarr",path=path)
    a=ts.open(dict(spec,kvstore=old.spec().to_json())).result()
    b=ts.open(dict(spec,kvstore=new.spec().to_json())).result()
    assert a.shape==b.shape and a.dtype==b.dtype
    name="/".join(path.split(".")[1:-1])
    if name in adapters:
        v=b.read().result()
        assert np.array_equal(v,adapters[name]) and not np.array_equal(v,a.read().result())
        digests[name]=hashlib.sha256(v.tobytes()).hexdigest()
    else:
        prefix=path.encode()+b"/"
        chunks=sorted(k for k in new.list().result() if k.startswith(prefix))
        old_chunks=sorted(k for k in old.list().result() if k.startswith(prefix))
        if chunks==old_chunks and all(hashlib.sha256(old.read(k).result().value).digest()==hashlib.sha256(new.read(k).result().value).digest() for k in chunks):
            continue
        stride=max(1,(16*1024*1024)//max(1,math.prod(a.shape[1:])*a.dtype.numpy_dtype.itemsize))
        for i in range(0,a.shape[0],stride):
            assert np.array_equal(a[i:min(i+stride,a.shape[0])].read().result(),b[i:min(i+stride,a.shape[0])].read().result()),name
assert len(digests)==len(adapters)==10
(r/"weight-audit.json").write_text(json.dumps(dict(total_tensor_leaves=len(keys),frozen_identical=len(keys)-len(digests),adapter_verified=10,per_adapter_sha256=digests),indent=2))
