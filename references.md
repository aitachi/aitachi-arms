# 参考论文与图表依据

## 本地论文

- Physical Intelligence，*π0.5: a Vision-Language-Action Model with Open-World Generalization*，arXiv:2504.16054v1。核对了本机 `Desktop/agent-paper/01_VLA` 中的 PDF，该条也见该目录上一级的 `papers.tsv`。SHA-256 为 `6a1029fd8ab6944b74cf22f5e5d30e60bc15699d964b2900af799b807a34b64c`。图表参照论文将模型对照和分条件结果分开展示的方式。 [论文](https://arxiv.org/abs/2504.16054)
- Xu 等，*RL Token: Bootstrapping Online RL with Vision-Language-Action Models*，arXiv:2604.23073v2。核对了本机下载的 `RL-Token_2604.23073.pdf`。SHA-256 为 `a64c94a365332756ee45c5762a630bae9bfa13fdba80bd626744883032ac4c8b`。离线部分参考论文的冻结视觉语言特征、可学习查询 token、重建目标和参考动作条件。在线部分沿用其闭环数据与动作块对照的设计。 [论文](https://arxiv.org/abs/2604.23073)

## 算法补充

- Hu 等，*LoRA: Low-Rank Adaptation of Large Language Models*，用于低秩适配与冻结参数设定。 [论文](https://arxiv.org/abs/2106.09685)
- Fujimoto 等，*Addressing Function Approximation Error in Actor-Critic Methods*，用于双 critic、目标平滑及延迟的演员更新。 [论文](https://arxiv.org/abs/1802.09477)

## 图表数据

- 图 1 使用本项目两轮 LoRA 日志和作业期间每秒一条的 GPU 采样。含优化阶段的短时低利用率记录。
- 图 2 使用本项目固定留出组动作误差、匹配窗口的残差结果和 RL Token 置零消融。不同面板的评估窗口数单独标示。
- 图 3 使用四条录制的实测 PiPER 末端反馈 XYZ。轨迹以毫米绘制，浅线用于显示监督过滤前的连续运动，实线标示符合原记录监督条件的部分。圆点和方块分别标示记录起点与终点。
