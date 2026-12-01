"""Fetch dependencies for the unrandomized plug_in_charger scene without scanning video data."""
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from huggingface_hub.hf_api import RepoFile

root=Path(sys.argv[1])
repo="RoboDojo-Benchmark/RoboDojo"
api=HfApi(endpoint="https://hf-mirror.com")
revision=api.dataset_info(repo).sha
paths=["Room/Simple_Room_nolight","Material/material_0122","Material/material_0564","Object/RoboDojo/Geometry/camera_stand","Sensor","Background"]
files=[]
for prefix in paths:
    for item in api.list_repo_tree(repo,path_in_repo="Assets/"+prefix,revision=revision,repo_type="dataset",recursive=True):
        if isinstance(item,RepoFile) and (prefix!="Background" or item.path.endswith("brown_photostudio_02_4k.hdr")):
            files.append(item.path)
def fetch(name):
    hf_hub_download(repo,name,revision=revision,repo_type="dataset",local_dir=root,endpoint="https://hf-mirror.com")
    return name
for path in ThreadPoolExecutor(4).map(fetch,files): print(path,flush=True)

