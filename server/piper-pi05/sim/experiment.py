"""Run one policy per process. Evaluation uses independent seeds shared by all policies."""
import argparse
import dataclasses
import json
import sys
import os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from insertion import Fixture,HERE
import numpy as np
OUTPUT=HERE
if os.environ.get("TWIN_URDF"):
    from twin_fixture import TwinClient as Fixture
    OUTPUT=HERE/"twin-transfer"
    OUTPUT.mkdir(exist_ok=True)

def controls():
    env=Fixture()
    rows=[]
    for seed in range(1000,1032):
        for name in ("oracle","hold","open"):
            env.reset(seed)
            initial=env.initial
            success=False
            for i in range(50):
                a=env.oracle() if name=="oracle" else env.state()
                if name=="open": a[-1]=.07
                _,success,drop=env.step(a)
                if success or drop: break
            rows.append(dict(policy=name,seed=seed,initial=initial,success=success,steps=i+1))
    (OUTPUT/"controls.json").write_text(json.dumps(rows))
    assert not any(r["success"] for r in rows if r["policy"]!="oracle")
    positives=sum(r["success"] for r in rows if r["policy"]=="oracle")
    if OUTPUT==HERE: assert positives==32
    else: assert positives>0, "cross-engine fixture has no demonstrated reachable seeds"


def run(mode):
    from piper_openpi import experiment_config,read_sources,CHECKPOINT,BASE
    from openpi.policies.policy_config import create_trained_policy
    from openpi.models.model import Observation,preprocess_observation
    from openpi.models.pi0 import make_attn_mask
    from rl_token import TokenAutoencoder
    from rlt_agent import ChunkTD3,ChunkBatch
    from offline_experiment import transform,undo
    from flax import nnx
    import jax
    import jax.numpy as jnp
    import torch
    torch.manual_seed(17)
    rng=np.random.default_rng(17)
    cfg=experiment_config("original-extended-b4",read_sources()[-1],600,23)
    stats=cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats
    checkpoint=cfg.checkpoint_dir/"599"
    options={}
    if mode=="base":
        checkpoint=CHECKPOINT
        cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,action_expert_variant="gemma_300m"))
        options=dict(norm_stats=stats)
    policy=create_trained_policy(cfg,checkpoint,sample_kwargs={"num_steps":10},**options)
    residual=mode in ("train","rl","bc")
    if residual:
        folder=BASE/"rlt/original-extended-b4/599"
        snapshot=torch.load(folder/"rl-token.pt",weights_only=True)
        token=TokenAutoencoder(snapshot["hidden"],snapshot["length"]).cuda().eval()
        token.load_state_dict(snapshot["state_dict"])
        agent=ChunkTD3()
        weights=torch.load(HERE/"td3.pt" if mode=="rl" else folder/"offline-residual-bc.pt",weights_only=True)
        agent.actor.load_state_dict(weights["state_dict"])
        agent.actor_target.load_state_dict(agent.actor.state_dict())
        definition,params=nnx.split(policy._model)
        @jax.jit
        def encode(params,obs):
            net=nnx.merge(definition,params)
            obs=preprocess_observation(None,obs,train=False)
            emb,valid,causal=net.embed_prefix(obs)
            (hidden,_),_=net.PaliGemma.llm([emb,None],mask=make_attn_mask(valid,causal),positions=jnp.cumsum(valid,axis=1)-1)
            n=(valid.shape[1]-cfg.model.max_token_len)//3
            return jnp.concatenate([hidden[:,:2*n],hidden[:,3*n:]],1),jnp.concatenate([valid[:,:2*n],valid[:,3*n:]],1)
    def gpu(x):
        return torch.as_tensor(np.array(x),dtype=torch.float32,device="cuda")
    def observe(seed,k):
        obs=env.obs()
        # Common random numbers for flow sampling, including diverging trajectories.
        policy._rng=jax.random.fold_in(jax.random.key(seed),k)
        ref=policy.infer(obs)["actions"][:5]
        if not residual: return None,ref,None
        pack=policy._input_transform(dict(obs))
        hidden,mask=encode(params,Observation.from_dict(jax.tree.map(lambda v:jnp.asarray(v)[None],pack)))
        with torch.no_grad():
            z,_=token.encode(gpu(hidden.astype(jnp.float32)),torch.as_tensor(np.array(mask),device="cuda"))
            x=torch.cat([z,transform(gpu(obs["state"])[None],stats["state"])],1)
            reference=transform(gpu(ref),stats["actions"]).reshape(1,-1)
        return x,ref,reference
    env=Fixture()
    replay=[]
    path=OUTPUT/(mode+".jsonl")
    completed=set()
    if mode!="train" and path.exists():
        completed={json.loads(line)["seed"] for line in path.read_text().splitlines()}
    with path.open("w" if mode=="train" else "a") as out:
        for seed in (range(24) if mode=="train" else range(1000,1032)):
            if seed in completed: continue
            env.reset(seed)
            initial=env.initial
            total=0.
            steps=0
            success=drop=False
            x,actions,ref=observe(seed,0)
            for k in range(10):
                if residual:
                    with torch.no_grad():
                        use=agent.actor(x,ref)
                        if mode=="train": use=ref+(use-ref+torch.randn_like(use)*.035).clamp(-.15,.15)
                        actions=undo(use.reshape(5,7),stats["actions"]).cpu().numpy()
                rewards=np.zeros(5,np.float32)
                for i,a in enumerate(actions):
                    rewards[i],success,drop=env.step(a)
                    steps+=1
                    if success or drop: break
                total+=float(rewards.sum())
                done=success or drop or k==9
                if not done or mode=="train":
                    nx,na,nr=observe(seed,k+1)
                if mode=="train":
                    # Agent commands are absolute setpoints, with servo rate limits inside the environment.
                    replay.append((x,ref,use,nx,nr,gpu(rewards)[None],gpu([i+1]),gpu([success or drop]),gpu([k==9 and not(success or drop)])))
                    if len(replay)>=12:
                        for _ in range(3):
                            batch=[replay[j] for j in rng.integers(0,len(replay),size=32)]
                            loss=agent.update(ChunkBatch(*(torch.cat(v) for v in zip(*batch))))
                if done: break
                x,actions,ref=nx,na,nr
            row=dict(policy=mode,seed=seed,initial=initial,success=bool(success),released=bool(drop),steps=steps,reward=total,depth_m=env.metrics()[0])
            if mode=="train":
                row.update(updates=agent.step)
                if agent.step: row.update(loss)
                torch.save(dict(state_dict=agent.actor.state_dict(),updates=agent.step),HERE/"td3.pt")
            print(json.dumps(row),file=out,flush=True)
            print(mode,seed,steps,success,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["controls","base","lora","train","bc","rl"])
    mode=p.parse_args().mode
    controls() if mode=="controls" else run(mode)

