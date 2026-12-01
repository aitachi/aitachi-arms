"""Audit seed pairing and derive all second-round plots from raw action/geometry traces."""
from collections import Counter
import gzip,json,math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest,beta
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"evidence/round2"
ENGINES=("mujoco","sapien")
POLICIES=("base","old-lora","old-rl","lora","rl","local-rl","ik")
NAMES=("Base","LoRA v1","RL v1","LoRA v2","RL abs","RL local","IK")
def read(name):
    with gzip.open(OUT/(name+".jsonl.gz"),"rt") as f:return [json.loads(line) for line in f]
def interval(s,n):
    p=s/n; z=1.959963984540054
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [max(0,(p+z*z/(2*n)-margin)/(1+z*z/n)),min(1,(p+z*z/(2*n)+margin)/(1+z*z/n))]
def reason(row):
    if row["success"]:return "success"
    if row["released"]:return "release"
    trace=row["trace"]
    if any(x[3] and .010<=x[1]<=.017 for x in trace):return "short_dwell"
    if not any(x[3] or x[5] for x in trace):return "never_fit"
    if not trace[-1][3]:return "lost_fit"
    return "short_depth" if trace[-1][1]<.010 else "overshoot"
def count(rows):
    return dict(n=len(rows),success=sum(x["success"] for x in rows),reasons=dict(Counter(map(reason,rows))),interval=interval(sum(x["success"] for x in rows),len(rows)))
def paired(a,b):
    wins=sum(y["success"] and not x["success"] for x,y in zip(a,b))
    losses=sum(x["success"] and not y["success"] for x,y in zip(a,b))
    n=len(a)
    def exact(k):
        lo=0 if k==0 else beta.ppf(.0125,k,n-k+1)
        hi=1 if k==n else beta.ppf(.9875,k+1,n-k)
        return lo,hi
    w,l=exact(wins),exact(losses)
    return dict(delta_ci_pp=[100*(w[0]-l[1]),100*(w[1]-l[0])],gains=wins,losses=losses,delta_pp=(wins-losses)*100/len(a),p=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.)
def main():
    data={}; hist={}; stats={}; pairs={}
    for e in ENGINES:
        rows={}; stats[e]={}; pairs[e]={}
        for p in POLICIES:
            items=read(e+"-"+p)
            if e=="mujoco" and p in ("base","old-lora","old-rl"):
                hist[p]=[v for v in items if 1000<=v["seed"]<1032]
                assert len(hist[p])==32
            for item in items:item["engine"]=e
            rows[p]=sorted([v for v in items if v["seed"]>=2000],key=lambda r:r["seed"])
            assert [v["seed"] for v in rows[p]]==list(range(2000,2100))
            for r in rows[p]:
                assert r["steps"]==len(r["trace"])
                assert all(np.isfinite([*t[:6],*t[6]]).all() for t in r["trace"])
                assert r["released"]==any(t[0]>.045 for t in r["trace"])
                assert r["success"]==(len(r["trace"])>=3 and all(t[3] and .010<=t[1]<=.017 for t in r["trace"][-3:]) and not r["released"])
            np.testing.assert_allclose([v["initial"] for v in rows[p]],[v["initial"] for v in rows["base"]],atol=1e-6,rtol=0)
            stats[e][p]=count(rows[p])
        for a,b in [("old-lora","lora"),("old-rl","rl"),("lora","rl"),("base","rl"),("rl","local-rl"),("old-rl","local-rl"),("lora","local-rl")]:pairs[e][a+"/"+b]=paired(rows[a],rows[b])
        data[e]=rows
    hist["grip-control"]=read("mujoco-grip-control")
    for p,old_name in zip(("base","old-lora","old-rl"),("base","lora","rl")):
        prior=[json.loads(v) for v in (ROOT/"evidence/sim"/(old_name+".jsonl")).read_text().splitlines()]
        for old,new in zip(prior,hist[p]):
            assert old["seed"]==new["seed"]
            np.testing.assert_allclose(old["initial"],new["initial"],atol=1e-6)
    init1,init2=[np.array([v["initial"] for v in data[e]["base"]]) for e in ENGINES]
    align=dict(joint_max_rad=float(abs(init1[:,:6]-init2[:,:6]).max()),socket_position_max_mm=float(1000*np.linalg.norm(init1[:,7:10]-init2[:,7:10],axis=1).max()),socket_rotation_max_deg=float(np.rad2deg(2*np.arccos(np.clip(abs((init1[:,10:]*init2[:,10:]).sum(1)),0,1))).max()))
    align["physical_depth_max_mm"]=1000*max(abs(a["trace"][0][4]-b["trace"][0][4]) for a,b in zip(data["mujoco"]["base"],data["sapien"]["base"]))
    assert align["joint_max_rad"] < 1e-6 and align["socket_position_max_mm"] < .001
    for a,b in zip(data["mujoco"]["base"],data["sapien"]["base"]):
        assert abs(a["trace"][0][4]-b["trace"][0][4]) < 1e-5
    historical={p:count(rows) for p,rows in hist.items()}
    replay_match={}
    matched_reasons={}
    for p,prior_name in zip(("base","old-lora","old-rl"),("base","lora","rl")):
        prior=[json.loads(v) for v in (ROOT/"evidence/sim"/(prior_name+".jsonl")).read_text().splitlines()]
        matched_reasons[p]=count([b for a,b in zip(prior,hist[p]) if all(a[k]==b[k] for k in ("success","released","steps"))])
        replay_match[p]=sum(all(a[k]==b[k] for k in ("success","released","steps")) for a,b in zip(prior,hist[p]))
    # One observed case per failure mechanism when present, deterministically selected by seed.
    pool=hist["old-lora"]+hist["old-rl"]+data["mujoco"]["lora"]+data["mujoco"]["rl"]+data["sapien"]["rl"]
    samples=[]
    for label in ("release","lost_fit","short_depth","never_fit","short_dwell","overshoot"):
        case=next((v for v in pool if reason(v)==label),None)
        if case is not None:samples.append((label,case))
    cases=[dict(engine=r["engine"],reason=k,seed=r["seed"],policy=r["policy"],steps=r["steps"],end_depth_mm=round(r["trace"][-1][1]*1000,2),end_radial_mm=round(r["trace"][-1][2]*1000,2),end_grip_mm=round(r["trace"][-1][0]*1000,2)) for k,r in samples]
    report=dict(policies=stats,pairs=pairs,historical=historical,replay_match=replay_match,matched_reasons=matched_reasons,initial_alignment=align,cases=cases)
    (OUT/"analysis.json").write_text(json.dumps(report,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True,layout="constrained")
    for ax,e in zip(axes,ENGINES):
        for i,p in enumerate(POLICIES):
            v=stats[e][p];y=v["success"];lo,hi=np.array(v["interval"])*100
            ax.errorbar(i,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt="o",capsize=4,color="#047775" if p in ("rl","lora") else "#58677a")
            ax.annotate(str(y),(i,y),xytext=(6,5),textcoords="offset points",fontsize=9)
        ax.set(xticks=range(len(POLICIES)),xticklabels=NAMES,ylim=(-7,110),title=e.upper());ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Successful insertions / 100 (Wilson 95% CI)")
    fig.savefig(ROOT/"figures/08-round2-paired.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,5.3),layout="constrained")
    for label,r in samples[:4]:
        tr=r["trace"];ticks=np.arange(1,len(tr)+1); name=f'{label} | {r["policy"]} | {r["seed"]}'
        axes[0].plot(ticks,[1000*t[0] for t in tr],".-",label=name,markersize=2.5)
        line,=axes[1].plot(ticks,np.clip([1000*t[1] for t in tr],-40,40),label=name)
        fit=[i for i,t in enumerate(tr) if t[3]]
        axes[1].scatter(ticks[fit],np.clip([1000*tr[i][1] for i in fit],-40,40),s=11,color=line.get_color())
    axes[0].axhline(45,ls="--",color="black",lw=.9);axes[0].set_ylabel("Gripper command (mm)");axes[0].legend(fontsize=8,ncol=2)
    axes[1].axhspan(10,17,color="#40836a",alpha=.18);axes[1].set_ylabel("Depth (mm, clipped +/-40)");axes[1].set_xlabel("Control step (50 ms); dots indicate both blades fit")
    for ax in axes:ax.grid(alpha=.17)
    fig.savefig(ROOT/"figures/09-round2-failures.png",dpi=170);plt.close(fig)
if __name__=="__main__":main()
