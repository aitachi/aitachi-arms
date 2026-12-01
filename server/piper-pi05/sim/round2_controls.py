import os,json
from insertion import Fixture,HERE
if os.environ.get("TWIN_URDF"):
    os.environ["PIPER_INITIAL_POSES"]=str(HERE/"round2/initial-poses.json")
    from twin_fixture import TwinClient as Fixture
engine="sapien" if os.environ.get("TWIN_URDF") else "mujoco"
env=Fixture()
with (HERE/"round2"/(engine+"-ik.jsonl")).open("w") as out:
    for seed in range(2000,2100):
        env.reset(seed)
        trace=[]
        for i in range(50):
            a=env.oracle()
            b=env.metrics()
            _,ok,drop=env.step(a)
            d,r,f=env.metrics()
            trace.append([float(a[6]),d,r,bool(f),b[0],bool(b[2]),[float(v) for v in a[:6]]])
            if ok or drop:break
        print(json.dumps(dict(seed=seed,policy="ik",initial=env.initial,trace=trace,success=bool(ok),released=bool(drop),steps=len(trace))),file=out,flush=True)

if engine=="mujoco":
    rows=[json.loads(v) for v in (HERE/"round2/mujoco-ik.jsonl").read_text().splitlines()]
    (HERE/"round2/initial-poses.json").write_text(json.dumps([{k:r[k] for k in ("seed","initial")} for r in rows]))
