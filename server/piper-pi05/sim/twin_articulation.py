"""Headless integration test of the unmodified RoboTwin PiPER embodiment in SAPIEN."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import sapien

urdf=Path(sys.argv[1]).resolve()
scene=sapien.Scene()
scene.set_timestep(.002)
loader=scene.create_urdf_loader()
loader.fix_root_link=True
arm=loader.load(str(urdf))
joints=arm.get_active_joints()
names=[j.name for j in joints]
assert set(names)=={f"joint{i}" for i in range(1,9)}
target=np.array([.18,.35,-.32,.10,.13,-.08,.012,.012])
target=np.array([target[int(name[5:])-1] for name in names])
for j in joints: j.set_drive_properties(1000,200)
runs=[]
for trial in range(2):
    arm.set_qpos(np.zeros(8))
    arm.set_qvel(np.zeros(8))
    for j,q in zip(joints,target): j.set_drive_target(float(q))
    for k in range(700):
        arm.set_qf(arm.compute_passive_force(True,True))
        scene.step()
    runs.append(arm.get_qpos().copy())
result=dict(urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),joints=names,target=target.tolist(),achieved=[r.tolist() for r in runs],max_abs_error=float(np.abs(runs[0]-target).max()),reset_repeat_max_abs_difference=float(np.abs(runs[0]-runs[1]).max()))
print(json.dumps(result))
assert result["max_abs_error"]<.01 and result["reset_repeat_max_abs_difference"]<.001

