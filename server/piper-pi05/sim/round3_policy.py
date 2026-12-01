"""Frozen batched OpenPI policy and a bounded, on-policy PPO correction to its six arm joints."""
import os,sys
from pathlib import Path
from insertion import HERE
sys.path.insert(0,str(HERE.parent))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR",str(HERE/"round3/.jaxcache"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
import numpy as np
import jax,jax.numpy as jnp
import torch
from torch import nn
from flax import nnx
from piper_openpi import read_sources,experiment_config
from rl_token import TokenAutoencoder
from openpi.policies.policy_config import create_trained_policy
from openpi.models.model import Observation,preprocess_observation
from openpi.models.pi0 import make_attn_mask
R=HERE/os.environ.get("PIPER_RUN_DIR","round3")

class Reference:
    def __init__(self,arm):
        cfg=experiment_config("round2",read_sources()[-1],300,177)
        path=cfg.checkpoint_dir/"399" if arm=="prior" else Path("/dev/shm/aitachi-r3/pi05_piper_rank32")/(R.name+"-"+arm)/"299"
        adapter_file=R/(arm+".safetensors")
        via_adapter=arm!="prior" and (not path.is_dir() or os.environ.get("R3_FROM_ADAPTER")=="1")
        if via_adapter:path=cfg.checkpoint_dir/"399"
        self.policy=create_trained_policy(cfg,path,sample_kwargs={"num_steps":10})
        if via_adapter:
            from safetensors.numpy import load_file
            state=nnx.state(self.policy._model)
            params=state.to_pure_dict()
            arrays=load_file(str(adapter_file))
            assert len(arrays)==10
            for name,values in arrays.items():
                node=params
                *prefix,leaf=name.split("/")
                for key in prefix:node=node[key]
                assert node[leaf].shape==values.shape
                node[leaf]=jnp.asarray(values,dtype=node[leaf].dtype)
            state.replace_by_pure_dict(params)
            nnx.update(self.policy._model,state)
        self.cfg=cfg
        self.stats=cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats["actions"]
        saved=torch.load(HERE/"round2/token.pt",weights_only=True)
        self.token=TokenAutoencoder(saved["hidden"],saved["length"]).cuda().eval()
        self.token.load_state_dict(saved["state_dict"])
        definition,self.params=nnx.split(self.policy._model)
        @jax.jit
        def extract(params,obs):
            net=nnx.merge(definition,params)
            obs=preprocess_observation(None,obs,train=False)
            emb,valid,causal=net.embed_prefix(obs)
            (hidden,_),_=net.PaliGemma.llm([emb,None],mask=make_attn_mask(valid,causal),positions=jnp.cumsum(valid,axis=1)-1)
            n=(valid.shape[1]-cfg.model.max_token_len)//3
            return jnp.concatenate([hidden[:,:2*n],hidden[:,3*n:]],1),jnp.concatenate([valid[:,:2*n],valid[:,3*n:]],1)
        self.extract=extract

    @torch.no_grad()
    def predict(self,obs,seeds,blocks,want_token):
        packs=[self.policy._input_transform(jax.tree.map(lambda x:x,o)) for o in obs]
        inputs=jax.tree.map(lambda *v:jnp.asarray(np.stack(v)),*packs)
        observation=Observation.from_dict(inputs)
        keys=[jax.random.split(jax.random.fold_in(jax.random.key(int(seed)),int(k)))[1] for seed,k in zip(seeds,blocks)]
        noise=jax.vmap(lambda key:jax.random.normal(key,(1,10,32))[0])(jnp.stack(keys))
        output=np.array(self.policy._sample_actions(keys[0],observation,noise=noise,num_steps=10))
        reference=np.stack([self.policy._output_transform(dict(state=np.array(inputs["state"][i]),actions=out))["actions"][:5] for i,out in enumerate(output)])
        if not want_token:return reference,None
        if getattr(self,"state_only",False):
            z=torch.zeros((len(obs),192),device="cuda")
        else:
            hidden,mask=self.extract(self.params,observation)
            h=torch.as_tensor(np.asarray(hidden,dtype=np.float32),device="cuda")
            valid=torch.as_tensor(np.array(mask),device="cuda")
            self.last_features=(h,valid)
            z,_=self.token.encode(h,valid)
        q=np.stack([o["state"] for o in obs])
        extra=np.concatenate([(q-np.array([1.52,1.78,-1.12,.1,.90,-.09,.026]))/np.array([.15]*6+[.02]),np.clip((reference-q[:,None,:])/np.array([.10]*6+[.02]),-3,3).reshape(len(q),35)],axis=1)
        features=torch.cat((nn.functional.layer_norm(z,(192,)),torch.as_tensor(extra,dtype=torch.float32,device="cuda")),dim=1)
        return reference,features

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(234,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh())
        self.actor=nn.Linear(64,6); self.value=nn.Linear(64,1)
        nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
        self.log_std=nn.Parameter(torch.full((6,),-1.35))
    def distribution(self,x):
        h=self.body(x)
        return torch.distributions.Normal(self.actor(h),self.log_std.clamp(-2.8,-.7).exp()),self.value(h).squeeze(-1)
    @staticmethod
    def apply_correction(ref,latent):
        result=ref.copy()
        result[:,:,:6]+=np.tanh(latent)[:,None,:]*np.array([.012,.012,.012,.015,.015,.015])
        return result

def optimize(agent,opt,rows):
    x=torch.stack([r[0] for r in rows]); actions=torch.stack([r[1] for r in rows])
    oldlog=torch.stack([r[2] for r in rows]); oldval=torch.stack([r[3] for r in rows])
    adv=torch.tensor([r[4] for r in rows],dtype=torch.float32,device="cuda")
    ret=oldval+adv
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
    metrics=[]
    for _ in range(4):
        for idx in torch.randperm(len(rows),device="cuda").split(32):
            dist,val=agent.distribution(x[idx])
            log=dist.log_prob(actions[idx]).sum(-1)
            ratio=(log-oldlog[idx]).exp()
            surrogate=torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx])
            vloss=(val-ret[idx]).square().mean()
            loss=-surrogate.mean()+.25*vloss-.002*dist.entropy().sum(-1).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(agent.parameters(),.5);opt.step()
            metrics.append([float(loss.detach()),float(vloss.detach()),float(((ratio-1).abs()>.2).float().mean())])
    return np.mean(metrics,axis=0).tolist()
