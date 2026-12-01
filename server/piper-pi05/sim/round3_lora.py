"""Collect paired-engine expert windows and fit matched LoRA arms with/without LeRobot transforms."""
import os,sys,json,dataclasses
from pathlib import Path
import numpy as np
from insertion import Fixture,HERE
from twin_fixture import TwinClient
sys.path.insert(0,str(HERE.parent))
from piper_openpi import PiperDataset,read_sources,experiment_config,upstream_train,weight_loaders
R=HERE/os.environ.get("PIPER_RUN_DIR","round3")
R.mkdir(exist_ok=True)
def collect():
    import gc
    for engine,cls in ([("mujoco",Fixture)] if os.environ.get("PIPER_MUJOCO_ONLY") else [("mujoco",Fixture),("sapien",TwinClient)]):
        env=cls()
        rows=[]
        for seed in range(7000,7200):
            env.reset(seed); commands=[]
            for i in range(50):
                a=env.oracle();commands.append(a)
                _,ok,drop=env.step(a)
                if ok or drop:break
            rows.append(dict(seed=seed,success=bool(ok),steps=len(commands)))
            if not ok:continue
            env.reset(seed);states=[];cams=[];wrists=[]
            for a in commands:
                o=env.obs();states.append(o["state"]);cams.append(o["image"]["base_0_rgb"]);wrists.append(o["image"]["left_wrist_0_rgb"])
                _,ok,drop=env.step(a)
            if not ok:
                rows[-1]["replay_unstable"]=True
                continue
            np.savez_compressed(R/f"demo-{engine}-{seed}.npz",q=np.stack(states),a=np.array(commands,dtype=np.float32),base=np.stack(cams),wrist=np.stack(wrists))
        (R/f"expert-{engine}.json").write_text(json.dumps(rows))
        del env;gc.collect()

class Mixed:
    def __init__(self,aug):
        import torch
        from lerobot.common.datasets.transforms import ImageTransforms,ImageTransformsConfig
        config=ImageTransformsConfig(enable=True,max_num_transforms=2)
        config.tfs={k:v for k,v in config.tfs.items() if k in ("brightness","contrast","saturation","sharpness")}
        assert len(config.tfs)==4,config.tfs
        self.transform=ImageTransforms(config) if aug else None
        self.rng=np.random.default_rng(177)
        self.real=PiperDataset(read_sources()[:-1],(0,))
        self.real.catalog=[v for v in self.real.catalog if np.max(self.real.files[v[0]]["action"][v[2]:v[2]+10,-1])<=.045]
        self.items={}
        self.docs={}
        for e in (["mujoco"] if os.environ.get("PIPER_MUJOCO_ONLY") else ["mujoco","sapien"]):
            self.items[e]=[]
            for p in sorted(R.glob(f"demo-{e}-*.npz")):
                with np.load(p) as z:self.docs[p]={k:z[k] for k in z.files}
                self.items[e].extend((p,i) for i in range(len(self.docs[p]["q"])))
            assert self.items[e]
        self.prototype=self.real[0]
    def __len__(self):return 4*max(len(self.real),*(len(x) for x in self.items.values()))
    def __getitem__(self,j):
        import torch
        j=int(j);kind=j%4
        if os.environ.get("PIPER_RUN_DIR")=="photo50":kind=0
        if kind==3:o=self.real[(j//4)%len(self.real)]
        else:
            e="mujoco" if os.environ.get("PIPER_MUJOCO_ONLY") else ("mujoco","sapien","sapien")[kind]
            choices=self.items[e]
            p,i=choices[((j if R.name=="photo50" else j//4)+(len(choices)//2 if kind==2 else 0))%len(choices)]
            d=self.docs[p];o=dict(self.prototype);o["image"]=dict(o["image"])
            o["state"]=d["q"][i].copy()
            o["actions"]=d["a"][np.minimum(np.arange(i,i+10),len(d["a"])-1)].copy()
            o["image"].update(base_0_rgb=d["base"][i],left_wrist_0_rgb=d["wrist"][i])
        if self.transform is not None:
            # One stacked tensor makes both camera frames share sampled photometric factors.
            cams=("base_0_rgb","left_wrist_0_rgb")
            pair=torch.from_numpy(np.stack([o["image"][k] for k in cams])).permute(0,3,1,2).float().div_(255.)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(self.rng.integers(2**31)))
                pair=self.transform(pair)
            o["image"].update(zip(cams,pair.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).numpy()))
        return o

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="collect":collect()
    else:
        import torch
        torch.set_num_threads(2)
        ds=Mixed(mode=="aug")
        cfg=experiment_config(R.name+"-"+mode,read_sources()[-1],300,177,4)
        initial=cfg.checkpoint_dir.parent/"round2/399/params"
        cfg=dataclasses.replace(cfg,checkpoint_base_dir="/dev/shm/aitachi-r3",weight_loader=weight_loaders.CheckpointWeightLoader(str(initial)))
        upstream_train(cfg,ds)
