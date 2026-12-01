"""Build exactly fifty deterministic, replay-verified insertion episodes."""
import hashlib,json,os,zipfile
from pathlib import Path
import numpy as np
from insertion import Fixture,HERE,PROMPT
from photo_check import check
R=HERE/os.environ["PIPER_RUN_DIR"]
def main():
    R.mkdir(exist_ok=True)
    check()
    env=Fixture()
    records=[]
    for seed in range(7000,7200):
        env.reset(seed)
        initial=list(env.initial)
        values={k:[] for k in ["q","a","base","wrist","reward","terminal","depth","fit"]}
        for i in range(50):
            obs=env.obs();a=env.oracle().astype(np.float32)
            reward,ok,drop=env.step(a)
            d,_,fit=env.metrics()
            for k,v in zip(values,[obs["state"],a,obs["image"]["base_0_rgb"],obs["image"]["left_wrist_0_rgb"],reward,ok or drop,d,fit]):values[k].append(v)
            if ok or drop:break
        if not ok:continue
        env.reset(seed)
        for i,a in enumerate(values["a"]):
            np.testing.assert_allclose(env.state(),values["q"][i],atol=1e-6)
            _,ok,drop=env.step(a)
        assert ok and not drop
        path=R/f"demo-mujoco-{seed}.npz"
        np.savez_compressed(path,**values,timestamp=np.arange(len(values["q"]))*0.05,initial=initial)
        records.append(dict(seed=seed,file=path.name,frames=len(values["a"]),final_depth_mm=d*1000,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if len(records)==50:break
    assert len(records)==50
    manifest=dict(task=PROMPT,geometry="photo-v1",frequency_hz=20,images="base,wrist RGB uint8 HWC 224x224",state_action="six joint positions rad,gripper opening m; absolute targets",depth_units="m",episode_terminal="3 consecutive steps at depth 10-17 mm, aligned and grasp retained",episodes=records,ppo_seeds=[8000,8127],test_seeds=[[2000,2099],[9000,9099]])
    (R/"manifest.json").write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(R/"mujoco-50.zip","w") as z:
        for name in ["manifest.json",*(r["file"] for r in records)]:z.write(R/name,name)
    print(len(records),sum(r["frames"] for r in records),flush=True)
if __name__=="__main__":main()
