"""Reset three official dual-X5 plug layouts and query rewards after no-op physics steps."""
import os
import json
import sys
from pathlib import Path

root=Path(sys.argv[1]).resolve()
output=Path(sys.argv[2]).resolve()
os.chdir(root)
sys.path.insert(0,str(root))
sys.path.insert(0,str(root/"XPolicyLab"))
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,enable_cameras=True).app
from omegaconf import OmegaConf
from utils.pipeline_utils import process_config,process_randomization
from task.RoboDojo.tasks.plug_in_charger import plug_in_charger

name="plug_in_charger"
eval_cfg=OmegaConf.load(root/"env_cfg/arx_x5.yml")
eval_cfg.task_name=name
cfg=OmegaConf.create({"eval_cfg":eval_cfg})
for field,config in eval_cfg.config.items():
    cfg[field]=OmegaConf.load(root/f"env_cfg/{field}/{config}.yml")
cfg.task_env=OmegaConf.load(root/f"task/RoboDojo/config/{name}.yml")
cfg,_=process_config(process_randomization(cfg),name)
cfg.sim.scene.num_envs=1
cfg.sim.device="cuda:0"
cfg.sim.seed=[0]
cfg.camera.default_frequency=25
env=plug_in_charger(cfg,app)
env.scene_manager.layout_manager.replay=True
rows=[]
for seed in (0,1,2):
    layout=root/f"Assets/Eval_Layout/RoboDojo/arx_x5/0/{name}_{seed}.json"
    env.scene_manager.layout_manager.set_saved_layout(0,json.loads(layout.read_text()))
    env.reset(seed=[seed])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    env.reward_manager.init_state()
    for i in range(50): env.sim_step(render=i%10==0)
    env.run_reward()
    reward=env.reward_manager.get_reward()
    rows.append(dict(layout=layout.name,physics_steps=50,reward=list(map(float,reward)),score=list(map(float,env.reward_manager.get_score(reward)))))
    output.write_text(json.dumps(rows,indent=2))
env.close()
app.close()

