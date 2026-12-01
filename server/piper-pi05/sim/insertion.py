"""PiPER pre-grasp insertion fixture, SI units; socket frame +Z points into the slots."""
import json
import os
from pathlib import Path
from xml.etree import ElementTree as E

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
HOME = np.array([1.52, 1.78, -1.12, .10, .90, -.09])
PROMPT = "Insert the plug into the white power strip."


def vec(values):
    return " ".join(str(float(x)) for x in values)


import photo_fixture as photo
PHOTO=os.environ.get("PIPER_FIXTURE")=="photo-v1"

def model():
    root = E.fromstring('<mujoco><compiler angle="radian" autolimits="true"/><option timestep=".002" gravity="0 0 0" integrator="implicitfast"/><worldbody><light pos="0 0 1.4"/><geom type="plane" size="1 1 .02" pos="0 0 -.15" rgba=".28 .33 .36 1"/></worldbody><actuator/></mujoco>')
    world = root.find("worldbody")
    parent = world
    joints = json.loads((HERE / "piper-joints.json").read_text())["joints"][:6]
    for i,joint in enumerate(joints):
        origin = joint["origin"]
        xyz = np.fromstring(origin["xyz"], sep=" ")
        if i and np.linalg.norm(xyz) > .015:
            E.SubElement(parent,"geom",type="capsule",fromto="0 0 0 "+vec(xyz),size=".022",contype="0",conaffinity="0")
        quat = Rotation.from_euler("xyz", np.fromstring(origin["rpy"],sep=" ")).as_quat(scalar_first=True)
        parent = E.SubElement(parent,"body",pos=vec(xyz),quat=vec(quat))
        E.SubElement(parent,"inertial",pos="0 0 0",mass=".28",diaginertia=".002 .002 .002")
        limits = joint["limit"]
        E.SubElement(parent,"joint",name=joint["name"],axis=joint["axis"],range=limits["lower"]+" "+limits["upper"],damping="2")
        E.SubElement(root.find("actuator"),"position",joint=joint["name"],kp="180",kv="8")
    E.SubElement(parent,"camera",name="wrist",pos=".00 -.065 .035",xyaxes="1 0 0 0 -.84 .54",fovy="83")
    if PHOTO:
        for pos,size,color in photo.plug():
            E.SubElement(parent,"geom",type="box",pos=vec(pos),size=vec(np.array(size)/2),rgba=color)
    else:
        E.SubElement(parent,"geom",type="box",pos="0 0 .127",size=".019 .012 .012",rgba=".06 .06 .07 1")
        for x in [-.008,.008]:
            E.SubElement(parent,"geom",name="pin"+str(x),type="box",pos=vec([x,0,.147]),size=".002 .003 .008",rgba=".72 .59 .3 1")
    E.SubElement(parent,"site",name="tip",pos="0 0 .155",size=".001")
    socket=E.SubElement(world,"body",name="socket",mocap="true")
    # Construct a slab with two rectangular through-slots, rather than intersecting solid collision boxes.
    for x0,x1,y0,y1 in photo.panels() if PHOTO else [(-.06,.06,-.028,-.0045),(-.06,.06,.0045,.028),(-.06,-.0115,-.0045,.0045),(-.0045,.0045,-.0045,.0045),(.0115,.06,-.0045,.0045)]:
        E.SubElement(socket,"geom",type="box",pos=vec([(x0+x1)/2,(y0+y1)/2,.0075]),size=vec([(x1-x0)/2,(y1-y0)/2,.0075]),rgba=".95 .95 .91 1")
    return mj.MjModel.from_xml_string(E.tostring(root,encoding="unicode"))


class Fixture:
    def __init__(self):
        self.m = model()
        self.d = mj.MjData(self.m)
        self.renderer = None
        self.tip = self.m.site("tip").id

    def reset(self,seed):
        rng = np.random.default_rng(seed)
        mj.mj_resetData(self.m,self.d)
        self.d.qpos[:] = HOME + rng.uniform(-.025,.025,6)
        self.d.ctrl[:] = self.d.qpos
        self.grip=.026
        self.hold=0
        self.released=False
        mj.mj_forward(self.m,self.d)
        self.R=self.d.site_xmat[self.tip].reshape(3,3).copy()
        self.R=self.R @ Rotation.from_euler("z",rng.uniform(-.04,.04)).as_matrix()
        self.center=self.d.site_xpos[self.tip]+self.R @ rng.uniform([-.004,-.004,.009],[.004,.004,.018])
        self.d.mocap_quat[0]=Rotation.from_matrix(self.R).as_quat(scalar_first=True)
        self.d.mocap_pos[0]=self.center
        mj.mj_forward(self.m,self.d)
        self.initial=self.state().tolist()+self.center.tolist()+self.d.mocap_quat[0].tolist()
        return self.metrics()

    def state(self):
        return np.r_[self.d.qpos,self.grip].astype(np.float32)

    def metrics(self):
        local=self.R.T@(self.d.site_xpos[self.tip]-self.center)
        orientation=self.R.T@self.d.site_xmat[self.tip].reshape(3,3)
        if PHOTO:return float(local[2]),float(np.linalg.norm(local[:2])),photo.fits(local,orientation)
        # Both rectangular blade corners must fit their assigned apertures.
        corners=np.array([[x+dx,dy,0] for x in [-.008,.008] for dx in [-.002,.002] for dy in [-.003,.003]])
        pts=corners@orientation.T+local
        offset=pts[:,:2]-np.array([[-.008,0]]*4+[[.008,0]]*4)
        fit=bool((np.abs(offset)<[.0035,.0045]).all())
        return float(local[2]), float(np.linalg.norm(local[:2])), fit

    def step(self,a):
        target=np.clip(a[:6],self.m.jnt_range[:,0],self.m.jnt_range[:,1])
        self.d.ctrl[:]=np.clip(target,self.d.qpos-.09,self.d.qpos+.09)
        self.grip=float(np.clip(a[6],0,.07))
        self.released |= self.grip>.045
        mj.mj_step(self.m,self.d,nstep=25)
        mj.mj_forward(self.m,self.d)
        depth,rad,fit=self.metrics()
        self.hold=self.hold+1 if fit and .010<=depth<=.017 and not self.released else 0
        success=self.hold>=3
        reward=-min(2.,50*(rad+abs(.012-depth))) + float(success)*5-float(self.released)
        return reward,success,self.released

    def oracle(self):
        jac=np.zeros((3,6))
        rot=np.zeros_like(jac)
        mj.mj_jacSite(self.m,self.d,jac,rot,self.tip)
        err=self.center+self.R[:,2]*.012-self.d.site_xpos[self.tip]
        ang=Rotation.from_matrix(self.R@self.d.site_xmat[self.tip].reshape(3,3).T).as_rotvec()
        dq=np.linalg.lstsq(np.vstack([jac,rot]),np.r_[err,ang],rcond=.001)[0]
        return np.r_[self.d.qpos+np.clip(dq,-.08,.08),.026]

    def obs(self):
        if self.renderer is None:
            self.renderer=mj.Renderer(self.m,224,224)
        cam=mj.MjvCamera()
        cam.lookat[:]=self.center
        cam.distance=.60
        cam.azimuth=35
        cam.elevation=-23
        def view(camera):
            self.renderer.update_scene(self.d,camera=camera)
            return self.renderer.render().copy()
        base,wrist=view(cam),view("wrist")
        return dict(state=self.state(),image=dict(base_0_rgb=base,left_wrist_0_rgb=wrist,right_wrist_0_rgb=np.zeros_like(base)),image_mask=dict(base_0_rgb=np.True_,left_wrist_0_rgb=np.True_,right_wrist_0_rgb=np.False_),prompt=PROMPT)

