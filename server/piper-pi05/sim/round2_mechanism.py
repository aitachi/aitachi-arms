"""Intervene on six-axis steering from first geometric alignment in historical timeouts."""
import json
import numpy as np
from insertion import HERE,Fixture
root=HERE/"round2"
env=Fixture()
result=[]
for mode in ("old-lora","old-rl"):
    original=[json.loads(l) for l in (root/("mujoco-"+mode+".jsonl")).read_text().splitlines()]
    rows=[r for r in original if 1000<=r["seed"]<1032]
    assert len(rows)==32
    for r in rows:
        if r["released"] or r["success"]:continue
        env.reset(r["seed"])
        switch=None
        axial_before=None
        for i,t in enumerate(r["trace"]):
            depth,rad,fit=env.metrics()
            if switch is None and fit:
                switch=i
                axial_before=t[1]-depth
            a=env.oracle() if switch is not None else np.asarray([*t[6],t[0]])
            # Preserve each actual grip command so treatment changes only six-axis motion.
            a[-1]=t[0]
            _,ok,drop=env.step(a)
            if switch is None:np.testing.assert_allclose(env.metrics()[:2],t[1:3],atol=1e-6,rtol=0)
            if ok or drop: break
        result.append(dict(policy=mode,seed=r["seed"],eligible_step=switch,success=bool(ok),steps=i+1,original_first_aligned_axial_change_m=axial_before))
(root/"steering-intervention.json").write_text(json.dumps(result,indent=2))
