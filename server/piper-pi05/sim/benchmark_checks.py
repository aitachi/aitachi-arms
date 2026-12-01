"""Isolate official success predicates on controlled states; never use as policy trials."""
import argparse
import ast
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np

def method(path,name):
    cls=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.ClassDef))
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==name)
    scope={"np":np}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
    return scope[name]

def dojo(root):
    sys.path.insert(0,str(root))
    from env.reward_manager.func_parser import Func_Parser
    from scipy.spatial.transform import Rotation
    parser=Func_Parser(1)
    task=method(root/"task/RoboDojo/tasks/plug_in_charger.py","run_reward")
    specs=[]
    class Recorder:
        def __getattr__(self,k):
            return lambda **kw:(k,kw)
        def check(self,calls):
            specs.extend(calls)
    task(NS(reward_manager=Recorder()))
    arms=[NS(type="target",arm_name=name) for name in ["left","right"]]
    identity=[0,0,0,1,0,0,0]
    parser.robot_origin_endpose=[{arm.arm_name:identity for arm in arms}]
    results=[]
    for label,z,x,tilt,arm,expect in [
        ("seated",.007,0,0,0,[1,1,1,1]),("shallow",.018,0,0,0,[0,1,1,1]),
        ("outside",.007,.09,0,0,[1,0,1,1]),("tilted",.007,0,13,0,[1,1,0,1]),
        ("arm displaced",.007,0,0,.18,[1,1,1,0])]:
        q=Rotation.from_euler("x",90+tilt,degrees=True).as_quat(scalar_first=True)
        def pose(inst_name,**kw):
            return ([x,0,z],q) if inst_name=="charger" else ([0,0,0],[1,0,0,0])
        def bbox(inst_name,**kw):
            extent=np.array([.007,.014,.007] if inst_name=="charger" else [.055,.028,.01])
            return list(itertools.product(*[[-v,v] for v in extent]))
        parser.layout_manager=NS(get_instance_name=lambda label,**kw:label,get_instance_pose=pose,get_instance_bbox_vertices=bbox)
        parser.robot_manager=NS(robot_list=arms,get_real_endpose=lambda r:[[arm if r.arm_name=="left" else 0,0,0,1,0,0,0]])
        scores=[int(getattr(parser,k)(dict(env_idx=0,pos_threshold=.15,rot_threshold=20,**kw))) for k,kw in specs]
        results.append(dict(case=label,expected=expect,observed=scores,passed=scores==expect))
    return results

def twin(root):
    import sapien
    pose=sapien.Pose
    # Use CPU PhysX contacts from free fall onto a fixed slab and score the actual contact positions.
    score=method(root/"envs/press_stapler.py","check_success")
    rows=[]
    for label,x,height,ticks,want in [("no contact",0,.08,1,False),("central contact",0,.04,90,True),("off-axis contact",.055,.04,90,False)]:
        scene=sapien.Scene([sapien.physx.PhysxCpuSystem()])
        scene.set_timestep(.002)
        b=scene.create_actor_builder()
        b.add_box_collision(half_size=[.09,.04,.01])
        b.set_initial_pose(pose([0,0,0]))
        b.build_static(name="048_stapler")
        b=scene.create_actor_builder()
        b.add_sphere_collision(radius=.005)
        b.set_initial_pose(pose([x,0,height]))
        b.build(name="finger")
        for i in range(ticks): scene.step()
        contacts=[np.asarray(pt.position) for c in scene.get_contacts() for pt in c.points]
        state=NS(stage_success_tag=False,stapler=NS(get_contact_point=lambda i:[0,0,.01]),get_gripper_actor_contact_position=lambda name:contacts)
        got=bool(score(state))
        rows.append(dict(case=label,contacts=len(contacts),observed=got,expected=want,passed=got==want))
    place=method(root/"envs/place_object_stand.py","check_success")
    for name,x,opened,want in [("aligned",.029,True,True),("boundary",.03,True,False),("closed",0,False,False)]:
        state=NS(object=NS(get_pose=lambda:pose([x,0,.02])),displaystand=NS(get_pose=lambda:pose([0,0,0])),robot=NS(is_left_gripper_open=lambda:opened,is_right_gripper_open=lambda:True))
        # SAPIEN transforms are float32. Use a value clearly outside the threshold for the rejection case.
        if name=="boundary": state.object.get_pose=lambda:pose([.0301,0,.02])
        got=bool(place(state))
        rows.append(dict(case=name,observed=got,expected=want,passed=got==want))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("suite",choices=["dojo","twin"])
    p.add_argument("root",type=Path)
    a=p.parse_args()
    rows=(dojo if a.suite=="dojo" else twin)(a.root.resolve())
    print(json.dumps(rows,indent=2))
    if not all(r["passed"] for r in rows): sys.exit(1)

