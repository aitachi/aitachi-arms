"""Phase annotation and rank-32 continuation with verified successful simulated trajectories."""
import sys, json, dataclasses
from pathlib import Path
import numpy as np
from insertion import Fixture,HERE
sys.path.insert(0,str(HERE.parent))
from piper_openpi import PiperDataset,read_sources,experiment_config,upstream_train,weight_loaders
OUT=HERE/"round2"
OUT.mkdir(exist_ok=True)

def stage(depth,fit):
    if not fit: return "align"
    if depth<.010: return "advance"
    if depth<=.017: return "seat"
    return "overshoot"

def make_data():
    env=Fixture()
    demos=[]
    audit=[]
    for seed in range(200,264):
        env.reset(seed)
        trajectory=[]
        for i in range(50):
            obs=env.obs()
            action=env.oracle()
            depth,rad,fit=env.metrics()
            trajectory.append((obs,action.copy(),stage(depth,fit)))
            _,success,drop=env.step(action)
            if success or drop: break
        audit.append(dict(seed=seed,success=bool(success),phases=[v[2] for v in trajectory]))
        if success:
            for i,(obs,_,phase) in enumerate(trajectory):
                obs["actions"]=np.stack([trajectory[min(j,len(trajectory)-1)][1] for j in range(i,i+10)]).astype("float32")
                demos.append(obs)
    (OUT/"demo-phases.json").write_text(json.dumps(audit))
    assert len(demos)>200
    src=read_sources()
    real=PiperDataset(src[:-1],(0,1,2))
    labels={}
    for name in src:
        part=PiperDataset([name],(0,))
        y=part.files[name]["action"][:,-1]
        labels[name]=["open" if a>.045 else "closing" if i and a<y[i-1]-.001 else "opening" if i and a>y[i-1]+.001 else "closed_or_holding" for i,a in enumerate(y)]
    (OUT/"recording-phases.json").write_text(json.dumps(labels))
    # Geometry is unobservable in the real recordings. Restrict near-hole training to held commands.
    real.catalog=[v for v in real.catalog if all(k=="closed_or_holding" for k in labels[v[0]][v[2]:v[2]+10])]
    class Mixed:
        def __len__(self): return 4*max(len(real),len(demos))
        def __getitem__(self,index):
            index=int(index)
            if index%4==3: return real[(index//4)%len(real)]
            return demos[(3*(index//4)+index%4)%len(demos)].copy()
    print("verified expert windows",len(demos),"real held windows",len(real),flush=True)
    return Mixed()

if __name__=="__main__":
    data=make_data()
    cfg=experiment_config("round2",read_sources()[-1],400,71,4)
    initial=cfg.checkpoint_dir.parent/"original-extended-b4/599/params"
    cfg=dataclasses.replace(cfg,checkpoint_base_dir="/dev/shm/aitachi-round2-ckpt",weight_loader=weight_loaders.CheckpointWeightLoader(str(initial)))
    upstream_train(cfg,data)
