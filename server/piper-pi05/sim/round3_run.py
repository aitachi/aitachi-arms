"""Pair models on identical physical resets and fit PPO using fresh rollouts only."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from insertion import Fixture,HERE
from twin_fixture import TwinClient
from round3_policy import Reference,ActorCritic,optimize,R

def initial_manifest():
    env=Fixture()
    manifest=[]
    for s in [*range(2000,2100),*range(8000,8128),*range(9000,9100)]:
        env.reset(s);manifest.append(dict(seed=s,initial=env.initial))
    (R/"initial.json").write_text(json.dumps(manifest))

def rollout(envs,seeds,ref,agent,explore=False):
    pending=iter(seeds)
    slots=[];completed=[];samples=[]
    def reset(env):
        seed=next(pending,None)
        if seed is None:return None
        env.reset(seed)
        return dict(seed=seed,initial=env.initial,k=0,trace=[],training=[])
    for env in envs:slots.append(reset(env))
    while any(r is not None for r in slots):
        active=next(i for i,r in enumerate(slots) if r is not None)
        observations=[env.obs() if row is not None else None for env,row in zip(envs,slots)]
        observations=[o if o is not None else observations[active] for o in observations]
        jobs=[r if r is not None else slots[active] for r in slots]
        acts,x=ref.predict(observations,[r["seed"] for r in jobs],[r["k"] for r in jobs],agent is not None)
        if agent is not None:
            with torch.no_grad():
                dist,values=agent.distribution(x)
                latent=dist.sample() if explore else dist.mean
                log=dist.log_prob(latent).sum(-1)
                acts=agent.apply_correction(acts,latent.cpu().numpy())
        for i,(env,row) in enumerate(zip(envs,slots)):
            if row is None:continue
            rewards=[]
            for a in acts[i]:
                reward,ok,drop=env.step(a)
                d,r,f=env.metrics()
                rewards.append(float(reward));row["trace"].append([float(d),float(r),bool(f),float(a[-1]),float(reward)])
                if ok or drop:break
            if explore:
                discounted=sum((.99**k)*v/5 for k,v in enumerate(rewards))
                row["training"].append((x[i].detach().clone(),latent[i].detach().clone(),log[i].detach().clone(),values[i].detach().clone(),discounted,len(rewards)))
            row["k"]+=1
            if ok or drop or row["k"]==10:
                tr=row.pop("training")
                if explore:
                    next_value=gae=0.
                    for state,action,lp,v,reward,n in reversed(tr):
                        gamma=.99**n
                        gae=reward+gamma*next_value-float(v)+gamma*.95*gae
                        samples.append((state,action,lp,v,gae))
                        next_value=float(v)
                row.update(success=bool(ok),released=bool(drop),steps=len(row["trace"]))
                completed.append(row);slots[i]=reset(env)
    return completed,samples

def close(envs):
    for env in envs:
        if isinstance(env,TwinClient):env.p.terminate();env.p.wait()
        elif env.renderer is not None:env.renderer.close()

def make_envs(engine,n):
    return [(Fixture if engine=="mujoco" else TwinClient)() for _ in range(n)]

def train(arm,ref,b):
    torch.manual_seed(831)
    agent=ActorCritic().cuda()
    opt=torch.optim.Adam(agent.parameters(),lr=.00015)
    pools={e:make_envs(e,b) for e in ("mujoco","sapien")}
    ck=R/f"ppo-{arm}.pt"
    try:
        with (R/f"training-{arm}.jsonl").open("w") as out:
            for update in range(8):
                experience=[]; episodes=[]
                for j,(e,pool) in enumerate(pools.items()):
                    start=8000+16*update+j*8
                    rows,tr=rollout(pool,range(start,start+8),ref,agent,True)
                    for r in rows:r["engine"]=e
                    episodes.extend(rows);experience.extend(tr)
                m=optimize(agent,opt,experience)
                print(json.dumps(dict(update=update+1,episodes=episodes,blocks=len(experience),loss=m[0],value_loss=m[1],clip_fraction=m[2])),file=out,flush=True)
                print("PPO",arm,update+1,len(experience),flush=True)
        torch.save(agent.state_dict(),ck)
    finally:
        for p in pools.values():close(p)

def evaluate(arm,ref,b):
    if arm!="prior":
        agent=ActorCritic().cuda().eval();agent.load_state_dict(torch.load(R/f"ppo-{arm}.pt",weights_only=True))
    for engine in ("mujoco","sapien"):
        envs=make_envs(engine,b)
        try:
            for method in (["lora"] if arm=="prior" else ["lora","ppo"]):
                path=R/f"eval-{engine}-{arm}-{method}.jsonl"
                done={r["seed"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
                seeds=[s for s in [*range(2000,2100),*range(9000,9100)] if s not in done]
                with path.open("a") as out:
                    for k in range(0,len(seeds),16):
                        rows,_=rollout(envs,seeds[k:k+16],ref,agent if method=="ppo" else None)
                        for r in rows:print(json.dumps(r),file=out)
                        out.flush()
                print("evaluated",engine,arm,method,flush=True)
        finally:close(envs)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=["plain","aug","prior"]);p.add_argument("--batch",type=int,default=3);args=p.parse_args()
    if not (R/"initial.json").exists():initial_manifest()
    os.environ["PIPER_INITIAL_POSES"]=str(R/"initial.json")
    ref=Reference(args.arm)
    if args.arm!="prior" and not (R/f"ppo-{args.arm}.pt").exists():train(args.arm,ref,args.batch)
    evaluate(args.arm,ref,args.batch)
