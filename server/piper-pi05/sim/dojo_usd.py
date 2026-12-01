"""Isaac Sim native asset integration smoke, independently of the full policy evaluator."""
import json
import sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]).resolve()
output=Path(sys.argv[2]).resolve()
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"width":320,"height":240})
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from pxr import Gf,Usd,UsdGeom,UsdPhysics,UsdLux
from isaacsim.sensors.camera import Camera
from scipy.spatial.transform import Rotation
world=World(stage_units_in_meters=1.,physics_dt=.004,rendering_dt=.02)
stage=world.stage
UsdLux.DomeLight.Define(stage, '/World/InspectionLight').CreateIntensityAttr(700.)
layout=json.loads((root/"Assets/Eval_Layout/RoboDojo/arx_x5/0/plug_in_charger_0.json").read_text())
world.scene.add(FixedCuboid("/World/Table",name="table",position=[0,-.05,.74],scale=[1.4,1.1,.05],size=1.))
def place(name,path,pos,q):
    xform=UsdGeom.Xform.Define(stage,"/World/"+name)
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xform.AddOrientOp().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
    asset=stage.DefinePrim("/World/"+name+"/asset")
    assert asset.GetReferences().AddReference(str(path))
    return asset
objects={}
for name in ["charger","socket"]:
    item=layout["Rigid"][name][0]
    objects[name]=place(name,root/f"Assets/Object/RoboDojo/Rigid/{name}/00000/object.usdz",item["default_pos"],item["default_ori"])
for name,x in [("left_x5",-.3),("right_x5",.3)]:
    objects[name]=place(name,root/"Assets/Robots/x5/ARX.usd",[x,-.45,.765],[.70710678,0,0,.70710678])
def info(prim):
    nodes=list(Usd.PrimRange(prim))
    return dict(prims=len(nodes),meshes=sum(n.IsA(UsdGeom.Mesh) for n in nodes),colliders=sum(n.HasAPI(UsdPhysics.CollisionAPI) for n in nodes),rigid_bodies=sum(n.HasAPI(UsdPhysics.RigidBodyAPI) for n in nodes),articulations=sum(n.HasAPI(UsdPhysics.ArticulationRootAPI) for n in nodes))
assets={name:info(prim) for name,prim in objects.items()}
assert all(v["meshes"] and v["colliders"] for v in assets.values()),assets
eye=np.array([0.,-.94,1.25])
forward=np.array([0.,-.12,.78])-eye
forward/=np.linalg.norm(forward)
left=np.cross([0,0,1],forward); left/=np.linalg.norm(left)
camera=Camera("/World/InspectionCamera",position=eye,resolution=(320,240))
camera.set_world_pose(eye,Rotation.from_matrix(np.stack([forward,left,np.cross(forward,left)],axis=1)).as_quat(scalar_first=True),camera_axes="world")
def bounds(name):
    b=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy]).ComputeWorldBound(objects[name]).ComputeAlignedRange()
    return np.array(b.GetMin()).tolist()+np.array(b.GetMax()).tolist()
world.reset()
camera.initialize()
camera.set_clipping_range(.01,100.)
camera.set_horizontal_aperture(.036)
camera.set_focal_length(.028)
camera.set_world_pose(eye,Rotation.from_matrix(np.stack([forward,left,np.cross(forward,left)],axis=1)).as_quat(scalar_first=True),camera_axes="world")
before={name:bounds(name) for name in ("charger","socket")}
for index in range(50): world.step(render=index%5==0)
after={name:bounds(name) for name in before}
assert world.current_time_step_index>=50 and all(np.isfinite(v).all() for v in after.values())
import omni.replicator.core as rep
for _ in range(3): rep.orchestrator.step(rt_subframes=4,pause_timeline=False)
rgb=np.asarray(camera.get_rgba())[...,:3]
image_stats=dict(shape=list(rgb.shape),std=float(rgb.std()) if rgb.size else 0)
if rgb.shape==(240,320,3) and image_stats["std"]>1:
    from PIL import Image
    Image.fromarray(rgb.astype("uint8")).save(output.with_suffix(".png"))
output.write_text(json.dumps(dict(layout="arx_x5/0/plug_in_charger_0",steps=world.current_time_step_index,assets=assets,bounds_before=before,bounds_after=after,rgb=image_stats),indent=2))
app.close()

