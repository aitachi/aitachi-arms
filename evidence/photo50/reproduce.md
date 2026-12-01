# 重放照片校准实验

在训练服务器现有 OpenPI π0.5 和 LeRobot 环境中，从项目的 sim 目录运行。沿用相同的 PiPER 归一化统计、第二轮 399 步检查点和第二轮 token 初始化。所需上游依赖版本见仓库的来源清单。

```sh
export PIPER_FIXTURE=photo-v1 PIPER_RUN_DIR=photo50 PIPER_MUJOCO_ONLY=1
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python photo_check.py
python photo_dataset.py
python photo_lerobot.py
python round3_lora.py aug
python export_adapter.py /dev/shm/aitachi-r3/pi05_piper_rank32/photo50-aug/299/params photo50/aug.safetensors
python photo_branches.py ppo
python photo_branches.py token
for method in prior lora ppo token
do
  python photo_branches.py "test-$method"
done
```

下载的 NPZ 压缩包可直接解压到 sim/photo50。manifest.json 按回合给出种子、帧数、最终深度和 SHA-256。LeRobot 格式压缩包在根目录含 meta 与 data，可用 LeRobotDataset 的 root 参数打开。训练封装会从原工作区读取提示、字段模板及历史归一化配置。

复用已发布的模型时，将本轮 piper-r32.safetensors 放为 sim/photo50/aug.safetensors，PPO 与 token 权重分别放为 sim/photo50/ppo.pt 和 sim/photo50/token-action.pt。完整校准检查点可用时优先加载它。仓库仅归档训练过的 LoRA 张量，仍需匹配的上游冻结权重。

复现历史几何时请取消 PIPER_FIXTURE。资料中的新集统计以末代策略闭环运行所得的逐种子记录为准。
