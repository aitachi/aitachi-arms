"""Verify paired trials, aggregate outcomes and render simulation figures."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"evidence/sim"
NAMES={"base":"π₀.₅ base","lora":"LoRA r32","bc":"Residual BC","rl":"RL Token TD3","oracle":"IK control","hold":"Hold still","open":"Open gripper"}

def readlines(name):
    return [json.loads(s) for s in (DIR/f"{name}.jsonl").read_text().splitlines()]

def wilson(k,n):
    z=1.95996398454
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0,center-width),min(1,center+width)]

def aggregate():
    controls=json.loads((DIR/"controls.json").read_text())
    rows={}
    for name in NAMES:
        trials=readlines(name) if name in ("base","lora","bc","rl") else [r for r in controls if r["policy"]==name]
        assert len(trials)==32 and sorted(r["seed"] for r in trials)==list(range(1000,1032))
        starts={r["seed"]:r["initial"] for r in trials}
        if name=="base": paired=starts
        else: assert starts==paired
        success=sum(r["success"] for r in trials)
        rows[name]=dict(n=len(trials),success=success,ci=wilson(success,len(trials)),median_steps=float(np.median([r["steps"] for r in trials])))
        if "released" in trials[0]:
            reasons=Counter("success" if r["success"] else "release" if r["released"] else "timeout" for r in trials)
            rows[name].update(released=reasons["release"],timeout=reasons["timeout"],median_final_depth_mm=float(np.median([r["depth_m"] for r in trials])*1000))
    train=readlines("train")
    result=dict(policies=rows,train_episodes=len(train),train_steps=sum(r["steps"] for r in train),critic_updates=train[-1]["updates"],actor_updates=train[-1]["updates"]//2)
    (DIR/"summary.json").write_text(json.dumps(result,indent=2))
    return rows

if __name__=="__main__":
    rows=aggregate()
    fig,ax=plt.subplots(1,2,figsize=(10.8,3.7),layout="constrained",gridspec_kw={"width_ratios":[1.1,1]})
    for i,(name,r) in enumerate(rows.items()):
        lo,hi=np.array(r["ci"])*100
        p=r["success"]/r["n"]*100
        ax[0].plot([lo,hi],[i,i],color="#0b7774",lw=2.5)
        ax[0].scatter(p,i,color="#183951",s=35,zorder=3)
    ax[0].set(yticks=range(len(rows)),yticklabels=list(NAMES.values()),xlim=(-4,104),xlabel="Success rate (%)",title="Paired trials and Wilson 95% intervals")
    ax[0].invert_yaxis()
    labels=list(NAMES)[:4]
    for i,k in enumerate(labels):
        r=rows[k]
        ax[1].barh(i,r["released"],color="#ac674e",label="Gripper opened" if i==0 else None)
        ax[1].barh(i,r["timeout"],left=r["released"],color="#6c8e9b",label="Time limit" if i==0 else None)
    ax[1].set(yticks=range(4),yticklabels=[NAMES[k] for k in labels],xlabel="Episodes",title="How policy episodes ended",xlim=(0,32))
    ax[1].invert_yaxis()
    ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    for axis in ax:
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="x",alpha=.15)
    fig.savefig(ROOT/"figures/04-paired-insertion.png",dpi=180)

