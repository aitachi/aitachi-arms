"""Re-render failure examples using saved physical joint and gripper commands."""
from insertion import Fixture,HERE
from PIL import Image,ImageDraw
import numpy as np,json
root=HERE/"round2"
def load(mode):
    return [json.loads(l) for l in (root/("mujoco-"+mode+".jsonl")).read_text().splitlines()]
old=[r for r in load("old-lora") if r["seed"]<1032]
new=load("local-rl")
def first(rows,pred):return next((v for v in rows if pred(v)),None)
tests=[
    ("Premature release",first(old,lambda v:v["released"])),
    ("Timeout / never fit",first(old,lambda v:not v["released"] and not any(t[3] or t[5] for t in v["trace"]))),
    ("Fit then timeout",first(old+new,lambda v:not(v["released"] or v["success"]) and any(t[3] or t[5] for t in v["trace"]))),
    ("Stable insertion",first(new,lambda v:v["success"]))]
rows=[item for item in tests if item[1] is not None]
env=Fixture()
canvas=Image.new("RGB",(630,145*len(rows)),"#f4f7f7");draw=ImageDraw.Draw(canvas)
evidence=[]
for i,(name,r) in enumerate(rows):
    env.reset(r["seed"])
    initial=env.obs()
    for t in r["trace"]:
        action=np.array([*t[6],t[0]])
        rew,ok,drop=env.step(action)
        np.testing.assert_allclose(env.metrics()[:2],t[1:3],atol=1e-6,rtol=0)
    end=env.obs()
    assert (bool(ok),bool(drop))==(r["success"],r["released"])
    y=i*145
    for j,(frame,cam) in enumerate([(initial,"base_0_rgb"),(initial,"left_wrist_0_rgb"),(end,"base_0_rgb"),(end,"left_wrist_0_rgb")]):
        canvas.paste(Image.fromarray(frame["image"][cam]).resize((125,125)),(j*154+10,y+18))
    draw.text((10,y+2),f'{name}   |   {r["policy"]}, seed {r["seed"]}   |   start (main, wrist) -> end (main, wrist)',fill="#18373d")
    evidence.append(dict(label=name,seed=r["seed"],policy=r["policy"],steps=r["steps"],verified=True))
canvas.save(root/"10-round2-replays.png")
(root/"frame-audit.json").write_text(json.dumps(evidence,indent=2))
