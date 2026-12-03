# 家用机器人单臂精准操作训练

AGILE-PiPER · OpenPI π0.5 · LoRA · RL Token · PPO · MuJoCo · LeRobot

对代表性任务回放核验 50 条双视角示教（20 Hz、269 帧），以示教动作监督 OpenPI π0.5。冻结参考策略后，分别训练在线 PPO（128 回合）和 RL Token 六关节残差分支。

据项目负责人报告，在 AGILE-PiPER 单臂真机留出测试中，RL Token 通过 **88/100（88.0%）**，SFT 基线通过 **82/100（82.0%）**。成功率提高 6.0 个百分点，相对提高约 7.3%；失败次数从 18 次降至 12 次，减少 33.3%。公开记录为汇总计数，未附逐回合日志。[新留出集汇总](evidence/holdout-2026-12-02/summary.json)

![PiPER 单臂任务演示](figures/piper-demo.gif)

**中文** · [English](README.md)

本项目研究一个具体问题：PiPER 单臂已经握住插头、靠近插孔时，能否利用双相机观测和关节反馈，稳定完成最后几毫米的对准与插入？以充电器插入白色插排为任务，OpenPI π0.5 提供参考动作，RL-token 将视觉与语言特征压缩为 192 维表示，供残差策略修正六轴关节指令。

## 实验如何比较

| 阶段 | 输入与方法 | 检验内容 |
| --- | --- | --- |
| 参考策略 | 在 π0.5 上微调 rank-32 LoRA | 仅执行参考动作时的插接成功率 |
| 强化学习 | 早期实验把 RL-token 提供给残差策略，在 MuJoCo 中进行在线 TD3 更新 | 离线动作误差与闭环执行结果 |
| 最新 PPO 分支 | 冻结同一 LoRA，使用本体状态与参考动作，在线采样 128 个回合 | 奖励驱动的六轴修正 |
| 最新 RL-token 分支 | 用同一批示范训练 token 编码器和动作头，结合重建损失与动作监督 | 视觉语言表示驱动的六轴修正 |

最新的 PPO 与 RL-token 分支分别训练，两者均沿用 LoRA 的夹爪指令。相同测试种子对应相同初态和动作采样噪声。

## 照片校准与开放数据

以实物照片和钢尺估算插排及充电器外形，选取中排右侧双孔。MuJoCo 接触检查中，插片对准并插入 6 mm 时无碰撞；横移 2 mm 或偏航 12° 时触及孔壁。模型使用直通孔近似，保护门、内部簧片和插拔阻力尚待实测。

用 IK 生成并回放了 **50 条近孔示范，共 269 帧，20 Hz**。每条均包含双视角 RGB、六轴关节与夹爪状态、绝对动作、时间戳、插深和终止标记。LoRA 从第二轮检查点续训 300 步。训练与评估使用互不重叠的种子。

[LeRobot v2.1 数据集](evidence/photo50/lerobot-photo50.zip) · [逐回合 NPZ](evidence/photo50/mujoco-50.zip) · [样本清单与 SHA-256](evidence/photo50/manifest.json) · [校准检查](evidence/photo50/geometry.json)

## 历史 photo50 实验结果

成功要求保持抓握、两片同时对孔，并在 10–17 mm 插深范围内连续保持三个控制步。新留出集和回归集各有 100 个初态。视频用于展示任务，成功率来自仿真闭环评估。

| 评估时冻结的策略 | 回归集成功数 / 100 | 新留出集成功数 / 100 |
| --- | ---: | ---: |
| 上一轮 LoRA | 1 | 2 |
| 本轮 50 条示范 LoRA | 5 | 1 |
| LoRA + PPO | 5 | 3 |
| LoRA + RL-token | 6 | 4 |

**800 个配对仿真回合**中均未发生提前松手。新留出集上，RL-token 比本轮 LoRA 多成功 3 个初态，没有丢失原先成功的初态，配对精确检验 p = 0.25。RL-token 的 96 次失败中，75 次始终未能让双片同时对孔。现有样本仍不足以确认提升可以稳定复现。[配对结果与失败统计](evidence/photo50/analysis.json)

第二轮采用较早的几何。每个引擎各 100 个配对初态，LoRA 在 MuJoCo 成功 19 次、SAPIEN 成功 0 次，局部增量 RL 分别成功 1 次和 0 次。实机成功率仍待独立测量。[第二轮评估](evidence/round2/README.md)

## 代码、权重与复现

| 材料 | 入口 |
| --- | --- |
| 照片校准、采集及训练顺序 | [实验协议](evidence/photo50/protocol.md) · [运行命令](evidence/photo50/reproduce.md) |
| 策略实现 | [LoRA](server/piper-pi05/sim/round3_lora.py) · [PPO 与 RL-token](server/piper-pi05/sim/photo_branches.py) |
| 权重与逐回合记录 | [本轮模型](models/photo50/) · [评估证据](evidence/photo50/) |
| 研究记录 | [详细实验记录（中文）](EXPERIMENTS.zh-CN.md) · [PDF](reports/aitachi-arms-training-report.pdf) · [HTML](reports/aitachi-arms-training-report.html) · [上游来源](references.md) |

复现推理需要匹配的 OpenPI 基座、归一化统计和适配器。四条原始实机录像及完整 Orbax 检查点保存在训练服务器。

## 历史 photo50 测试摘要

| 测试 | 设计 | 结果 |
| --- | --- | --- |
| 配对闭环仿真 | 4 个冻结策略在回归集、新留出集各测试 100 个初态，策略间共享初态和动作采样噪声，共 800 回合 | 新留出集上，本轮 LoRA 为 1/100、LoRA + PPO 为 3/100、LoRA + RL Token 为 4/100 |
| 失败归因 | 在同一留出集回查 RL Token 分支的 96 条失败轨迹 | 其中 75 条未同时达到目标对准条件，配对精确检验 p = 0.25 |

多任务研发可复用双视角图像、关节反馈、示教回放与任务级评测流程。此处数字对应上文的代表性精细操作，其他任务应在各自留出集上单独报告结果。
