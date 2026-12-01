"""Transfer test using RoboTwin's PiPER URDF in SAPIEN; binary protocol with a separate policy process."""
import os
import pickle
import subprocess
import sys
from pathlib import Path

import photo_fixture as photo
PHOTO=os.environ.get("PIPER_FIXTURE")=="photo-v1"

class TwinClient:
    def __init__(self):
        self.p=subprocess.Popen([os.environ["TWIN_PYTHON"],__file__,"worker",os.environ["TWIN_URDF"]],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        import atexit
        atexit.register(self.p.terminate)
    def call(self,name,*args):
        pickle.dump((name,args),self.p.stdin,protocol=4)
        self.p.stdin.flush()
        return pickle.load(self.p.stdout)
    def reset(self,seed):
        self.initial=self.call("reset",seed)
    def state(self): return self.call("state")
    def oracle(self): return self.call("oracle")
    def step(self,a): return self.call("step",a.tolist())
    def metrics(self): return self.call("metrics")
    def obs(self): return self.call("obs")

def worker(urdf):
    import numpy as np
    import sapien
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation as Rot
    import tempfile
    root=ET.parse(urdf)
    for mesh in root.iter("mesh"):
        name=mesh.get("filename")
        if name and not name.startswith("package:"):
            mesh.set("filename",str((urdf.parent/name).resolve()))
    plug=ET.SubElement(root.getroot(),"link",name="diagnostic_plug")
    for xyz,size,color in photo.plug() if PHOTO else [([0,0,.127],[.038,.024,.024],".07 .07 .08 1"),([-.008,0,.147],[.004,.006,.016],".7 .6 .35 1"),([.008,0,.147],[.004,.006,.016],".7 .6 .35 1")]:
        for kind in ["visual","collision"]:
            part=ET.SubElement(plug,kind)
            ET.SubElement(part,"origin",xyz=" ".join(map(str,xyz)))
            ET.SubElement(ET.SubElement(part,"geometry"),"box",size=" ".join(map(str,size)))
            if kind=="visual": ET.SubElement(ET.SubElement(part,"material",name="plug"+str(xyz)),"color",rgba=color)
    fixed=ET.SubElement(root.getroot(),"joint",name="fixture_mount",type="fixed")
    ET.SubElement(fixed,"parent",link="link6")
    ET.SubElement(fixed,"child",link="diagnostic_plug")
    file=tempfile.NamedTemporaryFile(suffix=".urdf",delete=False)
    root.write(file);file.close()
    scene=sapien.Scene()
    scene.set_timestep(.002)
    loader=scene.create_urdf_loader()
    loader.fix_root_link=True
    arm=loader.load(file.name)
    joints=arm.get_active_joints()
    assert [j.name for j in joints]==[f"joint{i}" for i in range(1,9)]
    links={x.name:x for x in arm.get_links()}
    link=links["diagnostic_plug"]
    for j in joints: j.set_drive_properties(180,8)
    builder=scene.create_actor_builder()
    for x0,x1,y0,y1 in photo.panels() if PHOTO else [(-.06,.06,-.028,-.0045),(-.06,.06,.0045,.028),(-.06,-.0115,-.0045,.0045),(-.0045,.0045,-.0045,.0045),(.0115,.06,-.0045,.0045)]:
        pose=sapien.Pose([(x0+x1)/2,(y0+y1)/2,.0075])
        size=[(x1-x0)/2,(y1-y0)/2,.0075]
        builder.add_box_collision(pose,half_size=size)
        builder.add_box_visual(pose,half_size=size,material=[.95,.95,.92])
    socket=builder.build_kinematic(name="white_strip")
    for component in [*arm.get_links(),socket.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)]:
        for shape in component.collision_shapes:
            shape.contact_offset=.0003
            shape.rest_offset=0
    scene.set_ambient_light([.65,.65,.65])
    scene.add_directional_light([.2,-.4,-1],[1.1,1.1,1.1])
    base=scene.add_camera("base",224,224,np.deg2rad(60),.01,3)
    wrist=scene.add_camera("wrist",224,224,np.deg2rad(83),.008,2)
    def look(pos,direction,up):
        forward=direction/np.linalg.norm(direction)
        left=np.cross(up,forward);left/=np.linalg.norm(left)
        return sapien.Pose(pos,Rot.from_matrix(np.stack([forward,left,np.cross(forward,left)],axis=1)).as_quat(scalar_first=True))
    def frame():
        pose=link.get_pose()
        R=Rot.from_quat(pose.q,scalar_first=True).as_matrix()
        return pose.p,R,pose.p+R[:,2]*.155
    shared = {}
    if os.environ.get("PIPER_INITIAL_POSES"):
        import json
        shared = {r["seed"]:r["initial"] for r in json.loads(Path(os.environ["PIPER_INITIAL_POSES"]).read_text())}
    class Env:
        def reset(self,seed):
            rng=np.random.default_rng(seed)
            q=np.r_[np.array([1.52,1.78,-1.12,.1,.90,-.09])+rng.uniform(-.025,.025,6),.013,.013]
            if shared: arm.set_root_pose(sapien.Pose())
            arm.set_qpos(q);arm.set_qvel(np.zeros(8))
            for j,v in zip(joints,q): j.set_drive_target(float(v))
            self.grip=.026;self.hold=0;self.released=False
            _,R,tip=frame()
            self.R=R@Rot.from_euler("z",rng.uniform(-.04,.04)).as_matrix()
            self.center=tip+self.R@rng.uniform([-.004,-.004,.009],[.004,.004,.018])
            quat=Rot.from_matrix(self.R).as_quat(scalar_first=True)
            if shared:
                # Register the whole robot/socket scene to the common world frame.
                # This preserves the sampled tip-to-hole transform and all joint angles.
                target=np.asarray(shared[seed])
                align=Rot.from_quat(target[10:],scalar_first=True)*Rot.from_quat(quat,scalar_first=True).inv()
                delta=target[7:10]-align.apply(self.center)
                arm.set_root_pose(sapien.Pose(delta,align.as_quat(scalar_first=True)))
                self.center=align.apply(self.center)+delta
                self.R=align.as_matrix()@self.R
                quat=Rot.from_matrix(self.R).as_quat(scalar_first=True)
                if np.dot(quat,target[10:])<0: quat=-quat
            socket.set_pose(sapien.Pose(self.center,quat))
            return self.state().tolist()+self.center.tolist()+quat.tolist()
        def shift_socket_for_audit(self,local_offset):
            self.center=self.center+self.R@np.asarray(local_offset)
            socket.set_pose(sapien.Pose(self.center,Rot.from_matrix(self.R).as_quat(scalar_first=True)))
        def state(self): return np.r_[arm.get_qpos()[:6],self.grip].astype(np.float32)
        def metrics(self):
            _,R,tip=frame()
            local=self.R.T@(tip-self.center)
            if PHOTO:return float(local[2]),float(np.linalg.norm(local[:2])),photo.fits(local,self.R.T@R)
            corners=np.array([[x+dx,dy,0] for x in [-.008,.008] for dx in [-.002,.002] for dy in [-.003,.003]])
            off=(corners@(self.R.T@R).T+local)[:,:2]-np.array([[-.008,0]]*4+[[.008,0]]*4)
            return float(local[2]),float(np.linalg.norm(local[:2])),bool((np.abs(off)<[.0035,.0045]).all())
        def step(self,a):
            q=arm.get_qpos()
            self.grip=float(np.clip(a[-1],0,.07))
            for j,v in zip(joints,np.r_[np.clip(a[:6],q[:6]-.09,q[:6]+.09),self.grip/2,self.grip/2]):
                limits=j.get_limits()[0]
                j.set_drive_target(float(np.clip(v,*limits)))
            self.released |= self.grip>.045
            for _ in range(25):
                arm.set_qf(arm.compute_passive_force(True,True));scene.step()
            depth,rad,fit=self.metrics()
            self.hold=self.hold+1 if fit and .010<=depth<=.017 and not self.released else 0
            success=self.hold>=3
            return -min(2,50*(rad+abs(.012-depth)))+5*success-self.released,success,self.released
        def oracle(self):
            q=arm.get_qpos().copy()
            _,R,t=frame()
            J=np.zeros((6,6))
            for i in range(6):
                test=q.copy();test[i]+=.0002
                arm.set_qpos(test)
                _,r2,t2=frame()
                J[:,i]=np.r_[(t2-t)/.0002,Rot.from_matrix(r2@R.T).as_rotvec()/.0002]
            arm.set_qpos(q)
            depth,radius,fit=self.metrics()
            target_depth=-.004 if depth<.001 and not fit else .013
            err=np.r_[self.center+self.R[:,2]*target_depth-t,Rot.from_matrix(self.R@R.T).as_rotvec()]
            return np.r_[q[:6]+np.clip(np.linalg.lstsq(J,err,rcond=.001)[0],-.08,.08),.026]
        def obs(self):
            p,R,_=frame()
            base.set_pose(look(self.center+[.34,.32,.26],np.array([-.34,-.32,-.26]),np.array([0.,0.,1.])))
            wrist.set_pose(look(p+R@[0,-.065,.035],R@np.array([0,.54,.84]),R@np.array([0,-.84,.54])))
            scene.update_render()
            def rgb(cam):
                cam.take_picture()
                return np.ascontiguousarray(np.clip(cam.get_picture("Color")[:,:,:3]*255,0,255).astype(np.uint8))
            a,b=rgb(base),rgb(wrist)
            return dict(state=self.state(),image=dict(base_0_rgb=a,left_wrist_0_rgb=b,right_wrist_0_rgb=np.zeros_like(a)),image_mask=dict(base_0_rgb=np.True_,left_wrist_0_rgb=np.True_,right_wrist_0_rgb=np.False_),prompt="Insert the plug into the white power strip.")
    env=Env()
    # Isolate SAPIEN native stdout from the binary worker channel.
    while True:
        try: name,args=pickle.load(sys.stdin.buffer)
        except EOFError: break
        value=getattr(env,name)(*args)
        pickle.dump(value,OUTPUT,protocol=4);OUTPUT.flush()
if __name__=="__main__":
    OUTPUT=os.fdopen(os.dup(1),"wb")
    os.dup2(2,1)
    worker(Path(sys.argv[2]).resolve())

