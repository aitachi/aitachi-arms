import json,os
import numpy as np
import mujoco
from insertion import Fixture,HERE
from scipy.spatial.transform import Rotation
from photo_fixture import panels

def check():
    env=Fixture()
    env.reset(7451)
    tip=env.d.site_xpos[env.tip].copy()
    axis=env.d.site_xmat[env.tip].reshape(3,3).copy()
    results=[]
    for shift,angle in [(0,0),(.002,0),(0,12)]:
        env.R=axis@Rotation.from_euler("z",angle,degrees=True).as_matrix()
        env.center=tip-env.R@np.array([shift,0,.006])
        env.d.mocap_pos[0]=env.center
        env.d.mocap_quat[0]=Rotation.from_matrix(env.R).as_quat(scalar_first=True)
        mujoco.mj_forward(env.m,env.d)
        socket=env.m.body("socket").id
        contacts=sum(socket in env.m.geom_bodyid[[c.geom1,c.geom2]] for c in env.d.contact)
        depth,_,fit=env.metrics()
        assert fit==(shift==0 and angle==0) and bool(contacts)!=fit,(fit,contacts)
        results.append(dict(offset_mm=shift*1000,yaw_deg=angle,contacts=int(contacts),fits=fit,depth_mm=depth*1000))
    print(json.dumps(dict(profile="photo-v1",panel_boxes=len(list(panels())),tests=results)))
if __name__=="__main__":check()
