"""Export the 10 learned LoRA arrays from an OpenPI Orbax checkpoint."""
import sys
from pathlib import Path
import numpy as np
from openpi.models.model import restore_params
from flax.traverse_util import flatten_dict
from safetensors.numpy import save_file,load_file

params=restore_params(Path(sys.argv[1]),restore_type=np.ndarray)
adapter={"/".join(k):v for k,v in flatten_dict(params).items() if any("lora" in part.lower() for part in k)}
assert len(adapter)==10 and sum(v.size for v in adapter.values())==22118400
save_file(adapter,sys.argv[2],metadata={"rank":"32","alpha":"32","checkpoint":"/".join(Path(sys.argv[1]).parts[-3:-1])})
check=load_file(sys.argv[2])
assert all(np.array_equal(v,check[k]) for k,v in adapter.items())

