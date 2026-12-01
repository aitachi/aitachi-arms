"""Validate common seeds within each engine and chart paired policy outcomes."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_results import ROOT,DIR,wilson

def measure(folder):
    controls=json.loads((folder/"controls.json").read_text())
    result={}
    canonical={}
    for name in ("base","lora","rl","oracle","hold","open"):
        if name in ("oracle","hold","open"): rows=[r for r in controls if r["policy"]==name]
        else: rows=[json.loads(s) for s in (folder/f"{name}.jsonl").read_text().splitlines()]
        rows.sort(key=lambda r:r["seed"])
        assert [r["seed"] for r in rows]==list(range(1000,1032))
        starts=np.array([r["initial"] for r in rows])
        if name=="base": canonical=starts
        np.testing.assert_allclose(canonical,starts,rtol=0,atol=1e-6)
        count=sum(r["success"] for r in rows)
        result[name]=dict(success=count,n=len(rows),ci=wilson(count,len(rows)),released=sum(r.get("released",False) for r in rows),median_steps=float(np.median([r["steps"] for r in rows])))
    return result

if __name__=="__main__":
    comparison={k:measure(p) for k,p in [("MuJoCo",DIR),("SAPIEN",DIR/"twin-transfer")]}
    (DIR/"engine-comparison.json").write_text(json.dumps(comparison,indent=2))
    fig,ax=plt.subplots(figsize=(8,2.8),layout="constrained")
    for name,shift,color in [("MuJoCo",-.13,"#12655c"),("SAPIEN",.13,"#c1734e")]:
        for i,key in enumerate(["base","lora","rl","oracle","hold","open"]):
            value=comparison[name][key]
            p=value["success"]/value["n"]*100
            lo,hi=np.array(value["ci"])*100
            ax.plot([i+shift]*2,[lo,hi],color=color,lw=2)
            ax.scatter(i+shift,p,s=35,color=color,label=name if i==0 else None)
    ax.set_xticks(range(6),["Base","LoRA","RL Token","IK control","Hold","Release"])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-6,106)
    ax.grid(axis="y",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,loc="upper left",ncol=2)
    fig.savefig(ROOT/"figures/06-engine-comparison.png",dpi=185)

