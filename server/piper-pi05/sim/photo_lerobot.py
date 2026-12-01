"""Export and re-open the fifty paired-camera episodes using the installed LeRobot dataset API."""
from pathlib import Path
import os,json,shutil
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from insertion import HERE,PROMPT
R=HERE/os.environ["PIPER_RUN_DIR"]
root=R/"lerobot"
joints=[f"joint_{i}" for i in range(1,7)]+["gripper"]
features={k:dict(dtype="float32",shape=(7,),names=joints) for k in ["observation.state","action"]}
for cam in ["base","wrist"]:
    features["observation.images."+cam]=dict(dtype="image",shape=(224,224,3),names=["height","width","channel"])
for name,dtype in [("next.reward","float32"),("next.done","bool"),("insertion.depth_m","float32"),("insertion.fit","bool")]:
    features[name]=dict(dtype=dtype,shape=(1,),names=None)
name="aitachi/mujoco-photo50"
episodes=json.loads((R/"manifest.json").read_text())["episodes"]
if not (root/"meta/info.json").exists():
    ds=LeRobotDataset.create(name,20,root=root,robot_type="piper",features=features,use_videos=False)
    for ep in episodes:
        with np.load(R/ep["file"]) as d:
            for i in range(ep["frames"]):
                frame={"task":PROMPT,"observation.state":d["q"][i],"action":d["a"][i],"observation.images.base":d["base"][i],"observation.images.wrist":d["wrist"][i]}
                for key,col in [("next.reward","reward"),("next.done","terminal"),("insertion.depth_m","depth"),("insertion.fit","fit")]:
                    frame[key]=np.asarray([d[col][i]],dtype=features[key]["dtype"])
                ds.add_frame(frame)
            ds.save_episode()
ds=LeRobotDataset(name,root=root)
assert ds.num_episodes==len(episodes)==50 and len(ds)==sum(r["frames"] for r in episodes)
offset=0
for ep in episodes:
    with np.load(R/ep["file"]) as d:
        for i in [0,ep["frames"]-1]:
            f=ds[offset+i]
            np.testing.assert_array_equal(f["action"].numpy(),d["a"][i])
            for cam in ["base","wrist"]:
                rgb=f["observation.images."+cam].permute(1,2,0).mul(255).round().byte().numpy()
                np.testing.assert_array_equal(rgb,d[cam][i])
        offset+=ep["frames"]
shutil.make_archive(str(R/"lerobot-photo50"),"zip",root)
print("verified",ds.num_episodes,len(ds))
