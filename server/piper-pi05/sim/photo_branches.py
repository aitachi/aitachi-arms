"""Independent PPO and supervised token branches from one frozen calibrated LoRA."""
import argparse,json
import numpy as np
import torch
from torch.nn import functional as F
from insertion import Fixture,PROMPT
from round3_policy import Reference,ActorCritic,optimize,R
from round3_run import rollout,close

def ppo(ref,pool):
    ref.state_only=True
    agent=ActorCritic().cuda()
    opt=torch.optim.Adam(agent.parameters(),lr=.00015)
    with (R/"ppo-train.jsonl").open("w") as out:
        for u in range(8):
            start=8000+16*u
            rows,exp=rollout(pool,range(start,start+16),ref,agent,True)
            m=optimize(agent,opt,exp)
            print(json.dumps(dict(update=u+1,seeds=[r["seed"] for r in rows],success=sum(r["success"] for r in rows),blocks=len(exp),loss=m)),file=out,flush=True)
            print("PPO update",u+1,flush=True)
    torch.save(agent.state_dict(),R/"ppo.pt")

def obs(d,i):
    return dict(state=d["q"][i],prompt=PROMPT,image=dict(base_0_rgb=d["base"][i],left_wrist_0_rgb=d["wrist"][i],right_wrist_0_rgb=np.zeros_like(d["base"][i])),image_mask=dict(base_0_rgb=np.True_,left_wrist_0_rgb=np.True_,right_wrist_0_rgb=np.False_))

def token(ref):
    agent=ActorCritic().cuda()
    opt=torch.optim.AdamW([*ref.token.parameters(),*agent.body.parameters(),*agent.actor.parameters()],lr=.0001)
    cap=torch.tensor([.012,.012,.012,.015,.015,.015],device="cuda")
    records=json.loads((R/"manifest.json").read_text())["episodes"]
    # Every episode contributes three time points. Cache frozen prefix features in host memory.
    samples=[]
    for r in records:
        with np.load(R/r["file"]) as z:
            d={k:z[k] for k in ["q","base","wrist","a"]}
        ids=np.linspace(0,len(d["q"])-1,3,dtype=int)
        a,x=ref.predict([obs(d,i) for i in ids],[r["seed"]]*3,ids.tolist(),True)
        h,mask=ref.last_features
        targets=np.stack([d["a"][np.minimum(i+np.arange(5),len(d["a"])-1),:6] for i in ids])
        delta=(torch.as_tensor(targets-a[:,:,:6],device="cuda",dtype=torch.float32).mean(1)/cap).clamp(-1,1)
        samples.append((h.cpu().half(),mask.cpu(),x[:,192:].cpu(),delta.cpu()))
    batches=[torch.cat(s) for s in zip(*samples)]
    ref.token.train()
    hist=[]
    for epoch in range(5):
        metrics=[]
        for ix in torch.randperm(len(batches[0])).split(3):
            h,mask,extra,target=[t[ix].cuda() for t in batches]
            h=h.float()
            z,_=ref.token.encode(h,mask)
            pred=agent.actor(agent.body(torch.cat([F.layer_norm(z,(192,)),extra],1))).tanh()
            action_loss=F.mse_loss(pred,target)
            recon=(ref.token(h,mask)[mask]-h[mask]).square().mean()
            loss=action_loss+.01*recon
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(ref.token.parameters(),1);opt.step()
            metrics.append([float(action_loss.detach()),float(recon.detach())])
        hist.append(np.mean(metrics,0).tolist())
        print("RL-token epoch",epoch+1,hist[-1],flush=True)
    torch.save(dict(token=ref.token.state_dict(),agent=agent.state_dict()),R/"token-action.pt")
    (R/"token-train.json").write_text(json.dumps(dict(epochs=hist,frames=len(batches[0]),source_episodes=len(records))))

def evaluate(ref,pool,method):
    agent=None
    if method in ("ppo","token"):
        agent=ActorCritic().cuda().eval()
        if method=="ppo":
            ref.state_only=True
            agent.load_state_dict(torch.load(R/"ppo.pt",weights_only=True))
        else:
            ck=torch.load(R/"token-action.pt",weights_only=True)
            ref.token.load_state_dict(ck["token"]);ref.token.eval()
            agent.load_state_dict(ck["agent"])
    path=R/f"test-{method}.jsonl"
    done={r["seed"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    seeds=[s for s in [*range(2000,2100),*range(9000,9100)] if s not in done]
    with path.open("a") as out:
        for k in range(0,len(seeds),12):
            rows,_=rollout(pool,seeds[k:k+12],ref,agent)
            for r in rows:print(json.dumps(r),file=out)
            out.flush()

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["ppo","token","test-prior","test-lora","test-ppo","test-token"]);stage=parser.parse_args().stage
    torch.manual_seed(831)
    ref=Reference("prior" if stage=="test-prior" else "aug")
    pool=[Fixture() for _ in range(3)]
    try:
        if stage=="ppo":ppo(ref,pool)
        elif stage=="token":token(ref)
        else:evaluate(ref,pool,stage[5:])
    finally:close(pool)
