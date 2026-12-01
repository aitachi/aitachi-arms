# aitachi-arms

PiPER 双相机插接实验。四条原始录制包含主视角、腕部视角、带时间戳的关节反馈和控制目标。实际任务由用户确认为将插头插入白色插排，训练提示为 `Insert the plug into the white power strip.`。

## 实验结果

| 工作 | 结果 |
| --- | --- |
| OpenPI 配置 | JAX 0.5.3 在 RTX 4090 D 上运行。16 个官方权重文件已校验。HTTP 200，两次 WebSocket 推理返回 `10×7` 有限动作，耗时 51.975 s 和 0.091 s。 |
| 对齐与增广 | 2,269 行原始记录，1,985 行对齐监督样本，20 个有效连续段，1,811 个十步原始动作窗。四条源录制各生成十个视觉版本，共 40 个版本。 |
| 原始组与增广组 | Rank 32，各 200 步，归一化动作 MAE 分别为 0.6022 和 0.6092。固定留出录像上，首轮增广组误差略高。 |
| 延长训练 | 从原始组继续 600 步，微批 4。归一化动作 MAE 为 0.2601，较原始组 200 步下降约 57%，较未微调基座 0.6562 下降约 60%。 |
| GPU 采样 | 续训优化阶段 243 个 1 秒采样。均值 98.9%，中位数 100%，234 个样本达到 90%，活跃区间峰值显存 8,611 MiB。 |
| RL Token 与残差 | 96 个训练窗和 32 个验证窗。冻结参考策略与残差行为克隆的归一化 MAE 为 0.2784 和 0.2602。关节 MAE 下降，夹爪 MAE 略升。 |
| 在线强化学习 | 当前只有离线录像。闭环学习需要可重置 PiPER 环境和可观察的成功奖励。本仓保留 TD3 组件和在线实验设计。 |

首轮按原始录制分组，最后一条原始录像留出验证。上述误差为开放环动作预测与记录命令之间的差异。模型选择使用这一条留出录像，闭环成功率和跨采集批次泛化仍待验证。

## 报告与图像

### 同一条留出录像上的 OpenPI 对照

四组均在同一条录像的 24 个采样动作窗上评估，误差越低越好。该录像也用于选择检查点。40 个视觉版本来自 4 次独立采集，验证证据仍限于其中 1 次采集。

| 策略 | 归一化动作 MAE | 六关节 RMSE（rad） | 夹爪 MAE（mm） |
| --- | ---: | ---: | ---: |
| π₀.₅-LIBERO 基座 | 0.6562 | 0.4343 | 29.88 |
| 原始数据，200 步 | 0.6022 | 0.4035 | 24.24 |
| 增广数据，200 步 | 0.6092 | 0.4060 | 25.52 |
| 原始数据，200 + 600 步 | **0.2601** | **0.1936** | **9.18** |

![训练损失与参数更新期间的 GPU 利用率](figures/01-training-and-gpu-2d.png)

续训同时增加了更新步数和微批大小，其收益无法单独归因于其中一项。GPU 利用率最低为 61%，243 个采样中有 9 个低于 90%。

### RL Token 的离线对照

残差实验单独抽取 32 个留出窗口，使用这些窗口上的冻结策略作为对照。两张表的抽样不同，应在各自表内比较。

| 策略 | 归一化动作 MAE | 六关节 MAE（rad） | 夹爪 MAE（mm） |
| --- | ---: | ---: | ---: |
| 冻结 LoRA 参考策略 | 0.2784 | 0.1533 | **8.47** |
| 离线残差行为克隆 | **0.2602** | **0.1415** | 8.64 |

![LoRA、残差行为克隆与 token 消融的离线比较](figures/02-offline-comparison-2d.png)

第 12 轮的 token 重建验证 MSE 为 0.5502，置零 token 为 0.5529。这一对照测量特征重建效果。残差策略的归一化动作误差下降 6.52%，夹爪误差增加约 0.17 mm。

### 闭环测试覆盖与复核

![四条原始采集的末端反馈轨迹与正交投影](figures/03-end-effector-trajectory-3d.png)

三维图展示示教中记录的末端反馈。当前实验没有插接仿真回合、接触力测量、基于环境奖励的策略训练记录或实机成功率。要检验插接能力，需要在可重置的插接场景中，用相同的一组初始位姿分别运行基座、LoRA 和 RL 策略，逐回合记录插入深度、成功判定、超时和异常接触，并报告成功次数、总回合数和置信区间。

复核数值可查阅[基座指标](evidence/base-holdout-metrics.json)、[三个 LoRA 检查点](evidence/final-lora-selection.json)、[离线残差指标](evidence/offline-bc-metrics.json)、[逐轮 token 消融](evidence/token-metrics.json)和[推理冒烟日志](evidence/smoke.log)。

### 完整报告与原图

- [HTML 对比报告](reports/aitachi-arms-training-report.html)
- [PDF 对比报告](reports/aitachi-arms-training-report.pdf)
- [2D 训练与 GPU 曲线](figures/01-training-and-gpu-2d.png)
- [2D LoRA、残差及 RL Token 对比](figures/02-offline-comparison-2d.png)
- [3D 末端反馈轨迹与正交投影](figures/03-end-effector-trajectory-3d.png)
- [参考论文与图表依据](references.md)
- [执行状态记录](workflow-status.txt)

`data/` 保存对齐清单与末端反馈坐标。`evidence/` 保存指标、GPU 采样和训练日志。`server/` 保存 Linux 服务器上的本项目代码与依赖、权重核验入口。原始双相机录像、完整增强数据和模型检查点保留在服务器数据盘。

## 服务器位置

| 内容 | 路径 |
| --- | --- |
| 项目入口 | `/root/autodl-tmp/aitachi-arms` |
| OpenPI 固定版本 | `/root/autodl-tmp/openpi05` |
| 官方 π₀.₅-LIBERO 权重 | `/root/autodl-tmp/openpi05-cache/checkpoints/pi05_libero` |
| 数据集 | `/root/autodl-tmp/aitachi-arms/dataset` |
| 最终 LoRA | `/root/autodl-tmp/aitachi-arms/checkpoints/pi05_piper_rank32/original-extended-b4/599` |
| RL Token 与残差头 | `/root/autodl-tmp/aitachi-arms/rlt/original-extended-b4/599` |

## 复现与验证

服务器运行时使用 Python 3.12 独立环境，复用镜像中的 CUDA 版 PyTorch 2.8。OpenPI 锁定 `215abfb217dbac7d5f1273282331b9b1866c0479`，LeRobot 锁定 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。安装时使用华为云 PyPI 镜像，权重从魔搭国内镜像获取并按官方 CRC32C 及配套摘要核验。

```bash
cd /root/autodl-tmp/aitachi-arms
PY=../openpi05/.venv312/bin/python
OPENPI_PYTHON="$PWD/$PY" bash ../openpi05-setup/smoke.sh
"$PY" piper_openpi.py --run original-extended-b4 --evaluate 599
```

复现实验时可为训练传入新的 `--run` 名称。首轮使用 `--steps 200 --batch-size 1`，分别设置 `--mode original` 和 `--mode augmented`。延长组用 `--steps 600 --batch-size 4 --init-run original --init-step 199`。RL Token 和残差入口为 `offline_experiment.py --step 599 --candidate original-extended-b4`。

本地重绘三组图需要 Python、NumPy 和 Matplotlib。重新生成同版 HTML/PDF 另需 Playwright 与本机 Microsoft Edge。

```powershell
python tools/plot_results.py
python tools/build_report.py
```
