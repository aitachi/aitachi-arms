"""Retrain a visual token, mix successful simulator replay with online TD3, and log paired trials."""
import os,sys,json,dataclasses
from pathlib import Path
import numpy as np
from insertion import Fixture,HERE
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR",str(HERE/"round2/.jaxcache"))
sys.path.insert(0,str(HERE.parent))
from piper_openpi import experiment_config,read_sources,CHECKPOINT,BASE
from openpi.policies.policy_config import create_trained_policy
from openpi.models.model import Observation,preprocess_observation
from openpi.models.pi0 import make_attn_mask
from flax import nnx
import jax,jax.numpy as jnp
import torch
from rl_token import TokenAutoencoder
from offline_experiment import transform,undo
from rlt_agent import ChunkTD3,ChunkBatch
if os.environ.get("TWIN_URDF"):
    os.environ["PIPER_INITIAL_POSES"]=str(HERE/"round2/initial-poses.json")
    from twin_fixture import TwinClient as Fixture
root=HERE/"round2"
engine="sapien" if os.environ.get("TWIN_URDF") else "mujoco"
mode=sys.argv[1]
# Serialize evaluation writers for the same engine and policy when runs resume.
import fcntl
lock=(root/(engine+"-"+mode+".lock")).open("a")
fcntl.flock(lock,fcntl.LOCK_EX)
if mode not in ("train","local-train"):
    result=root/(engine+"-"+mode+".jsonl")
    need=set(range(1000,1032)) if mode=="grip-control" else set(range(2000,2100))
    if engine=="mujoco" and mode in ("base","old-lora","old-rl"):need.update(range(1000,1032))
    if result.exists() and need.issubset({json.loads(v)["seed"] for v in result.read_text().splitlines()}): sys.exit(0)
old=mode.startswith("old") or mode=="base" or mode=="grip-control"
local=mode in ("local-train","local-rl")
training=mode in ("train","local-train")
runname="local-" if local else ""
residual=training or mode in ("rl","old-rl","local-rl")
torch.manual_seed(71)
rng=np.random.default_rng(71)
cfg=experiment_config("original-extended-b4",read_sources()[-1],400,71)
stats=cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats
ckpt=cfg.checkpoint_dir/"599" if old else Path("/dev/shm/aitachi-round2-ckpt/pi05_piper_rank32/round2/399")
if not old and not ckpt.is_dir(): ckpt=cfg.checkpoint_dir.parent/"round2/399"
options={}
if mode=="base":
    ckpt=CHECKPOINT
    cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,action_expert_variant="gemma_300m"))
    options["norm_stats"]=stats
policy=create_trained_policy(cfg,ckpt,sample_kwargs={"num_steps":10},**options)
env=Fixture()
def gpu(x): return torch.as_tensor(np.array(x),dtype=torch.float32,device="cuda")
if residual:
    prior=BASE/"rlt/original-extended-b4/599"
    snapshot=torch.load(prior/"rl-token.pt" if old or mode=="train" else root/"token.pt",weights_only=True)
    token=TokenAutoencoder(snapshot["hidden"],snapshot["length"]).cuda().eval()
    token.load_state_dict(snapshot["state_dict"])
    definition,params=nnx.split(policy._model)
    @jax.jit
    def encode(params,obs):
        net=nnx.merge(definition,params)
        obs=preprocess_observation(None,obs,train=False)
        emb,valid,causal=net.embed_prefix(obs)
        (hidden,_),_=net.PaliGemma.llm([emb,None],mask=make_attn_mask(valid,causal),positions=jnp.cumsum(valid,axis=1)-1)
        n=(valid.shape[1]-cfg.model.max_token_len)//3
        return jnp.concatenate([hidden[:,:2*n],hidden[:,3*n:]],1),jnp.concatenate([valid[:,:2*n],valid[:,3*n:]],1)
    def features(obs):
        pack=policy._input_transform(dict(obs))
        h,m=encode(params,Observation.from_dict(jax.tree.map(lambda v:jnp.asarray(v)[None],pack)))
        return gpu(h.astype(jnp.float32)),torch.as_tensor(np.array(m),device="cuda")
    agent=ChunkTD3()
    if local:
        agent.actor.residual_cap.fill_(1.)
        agent.actor_target.residual_cap.fill_(1.)
    if not training:
        agent.actor.load_state_dict(torch.load(HERE/"td3.pt" if old else root/(runname+"actor.pt"),weights_only=True)["state_dict"])
    if mode=="train":
        opt=torch.optim.AdamW(token.parameters(),lr=1e-5)
        token.train()
        losses=[]
        for seed in range(300,324):
            env.reset(seed)
            for _ in range(20):
                h,m=features(env.obs())
                pred=token(h,m)
                loss=(pred[m]-h[m]).square().mean()
                opt.zero_grad();loss.backward();opt.step()
                losses.append(float(loss.detach()))
                _,ok,drop=env.step(env.oracle())
                if ok or drop: break
        token.eval()
        torch.save(dict(hidden=snapshot["hidden"],length=snapshot["length"],state_dict=token.state_dict()),root/"token.pt")
        (root/"token-loss.json").write_text(json.dumps(losses))
# Units for local actor targets are joint increments relative to the latest
# measured state (radians and meters). The reference still comes from LoRA.
scale=gpu([.10]*6+[.008]) if local else None
def local_state(state):
    return (state-gpu([1.52,1.78,-1.12,.1,.90,-.09,.026]))/gpu([.12]*6+[.01])
def observe(seed,k):
    global measured
    obs=env.obs()
    measured=gpu(obs["state"]) if local else None
    policy._rng=jax.random.fold_in(jax.random.key(seed),k)
    acts=policy.infer(obs)["actions"][:5]
    if not residual:return None,acts,None
    with torch.no_grad():
        h,m=features(obs)
        z,_=token.encode(h,m)
        x=torch.cat((z,transform(gpu(obs["state"])[None],stats["state"])),1)
        ref=transform(gpu(acts),stats["actions"]).reshape(1,-1)
        if local:
            ref=((gpu(acts)-measured)/scale).clamp(-1,1).reshape(1,-1)*.15
            x=torch.cat((z,local_state(measured)[None]),1)
    return x,acts,ref
def collect(seed,expert=False,online=False):
    env.reset(seed)
    row=dict(seed=seed,policy=mode,initial=env.initial,trace=[],expert=expert)
    x,acts,ref=observe(seed,0)
    transitions=[]
    for k in range(10):
        origin=measured.clone() if local else None
        if residual and not expert:
            with torch.no_grad():
                use=agent.actor(x,ref)
                if online:
                    cap=1. if local else .15
                    use=ref+(use-ref+.018*torch.randn_like(use)).clamp(-cap,cap)
                acts=(origin+use.reshape(5,7)*scale if local else undo(use.reshape(5,7),stats["actions"])).cpu().numpy()
        rewards=np.zeros(5,np.float32)
        commands=[]
        for i in range(5):
            a=env.oracle() if expert else acts[i].copy()
            if mode=="grip-control": a[6]=.026
            before=env.metrics()
            rewards[i],ok,drop=env.step(a)
            d,r,f=env.metrics()
            row["trace"].append([float(a[6]),float(d),float(r),bool(f),float(before[0]),bool(before[2]),[float(v) for v in a[:6]]])
            commands.append(a)
            if ok or drop:break
        done=ok or drop or k==9
        if not done or training:nx,na,nr=observe(seed,k+1)
        if training:
            if expert:
                pad=commands+[commands[-1]]*(5-len(commands))
                use=(((gpu(pad)-origin)/scale) if local else transform(gpu(pad),stats["actions"])).reshape(1,-1)
            transitions.append((x,ref,use,nx,nr,gpu(rewards)[None],gpu([i+1]),gpu([ok or drop]),gpu([k==9 and not(ok or drop)])))
            if online:
                replay.append(transitions[-1])
                for _ in range(3):
                    batch=[demo[j] for j in rng.integers(len(demo),size=8)]+[replay[j] for j in rng.integers(len(replay),size=24)]
                    row.update(agent.update(ChunkBatch(*(torch.cat(v) for v in zip(*batch)))))
                    if local and agent.step%2==0:
                        imitation(batch[:8])
        if done:break
        x,acts,ref=nx,na,nr
    row.update(success=bool(ok),released=bool(drop),steps=len(row["trace"]))
    return row,transitions
def imitation(batch):
    x,ref,expert=map(torch.cat,zip(*(v[:3] for v in batch)))
    loss=(agent.actor(x,ref)-expert).square().mean()
    agent.actor_opt.zero_grad();loss.backward();agent.actor_opt.step()
if training:
    demo=[];replay=[]
    with (root/(runname+"success-replay.jsonl")).open("w") as out:
        for seed in range(400,432):
            row,tr=collect(seed,expert=True)
            if row["success"]: demo.extend(tr)
            print(json.dumps(row),file=out,flush=True)
    assert len(demo)>=32
    # Initialize from expert commands in the same residual action parameterization.
    for _ in range(700 if local else 150):
        batch=[demo[j] for j in rng.integers(len(demo),size=24)]
        imitation(batch)
    agent.actor_target.load_state_dict(agent.actor.state_dict())
    with (root/(runname+"online.jsonl")).open("w") as out:
        for seed in (range(600,648) if local else range(500,548)):
            row,_=collect(seed,online=True)
            row["updates"]=agent.step
            print(json.dumps(row),file=out,flush=True)
    torch.save(dict(state_dict=agent.actor.state_dict(),updates=agent.step),root/(runname+"actor.pt"))
else:
    file=root/(engine+"-"+mode+".jsonl")
    completed={json.loads(v)["seed"] for v in file.read_text().splitlines()} if file.exists() else set()
    # Historical seeds are separate diagnostic replays, excluded from all new evaluation counts.
    seeds=list(range(2000,2100))
    if mode=="grip-control":seeds=list(range(1000,1032))
    elif engine=="mujoco" and old:seeds=list(range(1000,1032))+seeds
    with file.open("a") as out:
        if mode=="lora" and engine=="mujoco":
            from piper_openpi import PiperDataset
            ds=PiperDataset([read_sources()[-1]],(0,))
            policy._rng=jax.random.key(0)
            errors=[]
            for idx in np.unique(np.linspace(0,len(ds)-1,24).astype(int)):
                sample=ds.raw(int(idx))
                target=sample.pop("actions")
                errors.append(policy.infer(sample)["actions"]-target)
            err=np.concatenate(errors).astype(float)
            norm=stats["actions"]
            metrics=dict(n=len(errors),
                         joint_rmse_rad=float(np.mean(err[:,:6]**2)**.5),
                         gripper_mae_m=float(np.abs(err[:,6]).mean()),
                         normalized_mae=float(np.mean(np.abs(err)*2/(np.array(norm.q99)-np.array(norm.q01)+1e-6))))
            (root/"real-holdout.json").write_text(json.dumps(metrics))
        for seed in seeds:
            if seed in completed:continue
            row,_=collect(seed)
            print(json.dumps(row),file=out,flush=True)
