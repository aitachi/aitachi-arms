# 参考论文与图表依据

## 本地论文

- Physical Intelligence，*π0.5: a Vision-Language-Action Model with Open-World Generalization*，arXiv:2504.16054v1。核对了本机 `Desktop/agent-paper/01_VLA` 中的 PDF，该条也见该目录上一级的 `papers.tsv`。SHA-256 为 `6a1029fd8ab6944b74cf22f5e5d30e60bc15699d964b2900af799b807a34b64c`。图表参照论文将模型对照和分条件结果分开展示的方式。 [论文](https://arxiv.org/abs/2504.16054)
- Xu 等，*RL Token: Bootstrapping Online RL with Vision-Language-Action Models*，arXiv:2604.23073v2。核对了本机下载的 `RL-Token_2604.23073.pdf`。SHA-256 为 `a64c94a365332756ee45c5762a630bae9bfa13fdba80bd626744883032ac4c8b`。离线部分参考论文的冻结视觉语言特征、可学习查询 token、重建目标和参考动作条件。在线部分沿用其闭环数据与动作块对照的设计。 [论文](https://arxiv.org/abs/2604.23073)

- 本地 NeurIPS 2025 论文 *BridgeVLA*（arXiv:2506.07961），图 1–2 将三维观测投影到多个正交视图。本项目图 3 采用同一示教轨迹的三维视图与正交投影以便核对空间方向。PDF 的 SHA-256 为 `9076d1b5e3c4f746d9f1280b2d87cf6c761dc20b0ce6504edd28c00319bd9bf1`。[论文](https://arxiv.org/abs/2506.07961)

## 算法补充

- Hu 等，*LoRA: Low-Rank Adaptation of Large Language Models*，用于低秩适配与冻结参数设定。 [论文](https://arxiv.org/abs/2106.09685)
- Fujimoto 等，*Addressing Function Approximation Error in Actor-Critic Methods*，用于双 critic、目标平滑及延迟的演员更新。 [论文](https://arxiv.org/abs/1802.09477)

## 图表数据

- 图 1 使用本项目两轮 LoRA 日志和作业期间每秒一条的 GPU 采样。含优化阶段的短时低利用率记录。
- 图 2 使用本项目固定留出组动作误差、匹配窗口的残差结果和 RL Token 置零消融。不同面板的评估窗口数单独标示。
- 图 3 使用四条录制的实测 PiPER 末端反馈 XYZ。轨迹以毫米绘制，浅线用于显示监督过滤前的连续运动，实线标示符合原记录监督条件的部分。圆点和方块分别标示记录起点与终点。
- 图 4、6 的分母为每个策略在各自引擎中的 32 个固定验证种子。图 5 为 MuJoCo 原生双相机渲染。指标来自本次实验的逐回合记录。

## 仿真软件与模型来源

- MuJoCo 近孔场景使用 PiPER 官方关节原点、轴和限位，源提交为 `ac41fcbcdda598f01b51cf6175ed9a24d0dacadc`。[PiPER URDF](https://github.com/agilexrobotics/piper_ros/blob/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc/src/piper_description/urdf/piper_description.urdf)
- RoboTwin 源提交为 `b7de34ca747f75825367dc53cf6dc05e3c531c05`。使用 SAPIEN 3.0.0b1、官方 PiPER URDF、渲染冒烟和相关任务的成功判据。[RoboTwin 仓库版本](https://github.com/RoboTwin-Platform/RoboTwin/tree/b7de34ca747f75825367dc53cf6dc05e3c531c05) · [官方资产](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)
- RoboDojo 源提交为 `c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921`。插接任务使用双 ARX X5 配置，资产仓库版本为 `1127bda94f172d757386945af3eb3a6754d1a4e6`。[官方任务定义](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921/task/RoboDojo/tasks/plug_in_charger.py) · [官方任务资产](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/1127bda94f172d757386945af3eb3a6754d1a4e6/Assets)
