# aitachi-arms

PiPER 双相机插接实验。四条原始录制包含主视角、腕部视角、带时间戳的关节反馈和控制目标。实际任务由用户确认为将插头插入白色插排，训练提示为 `Insert the plug into the white power strip.`。

## 实验结果

### 可重置仿真的配对结果

近孔插接从已持稳插头开始，每条策略均使用种子 1000–1031，验证了全部初态完全一致。两插片对准且进入 10–17 mm、维持三个控制步判成功。夹爪开度超过 45 mm 提前终止。每回合限时 2.5 秒。

| 策略 | 成功 / 试次 | 提前松开 | 超时 | 成功率 Wilson 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| π₀.₅ 基座 | 0 / 32 | 32 | 0 | 0–10.7% |
| Rank 32 LoRA | 0 / 32 | 14 | 18 | 0–10.7% |
| 离线残差 BC | 0 / 32 | 11 | 21 | 0–10.7% |
| RL Token TD3 | 0 / 32 | 14 | 18 | 0–10.7% |
| 读取目标位姿的 IK 控制器 | 32 / 32 | 0 | 0 | 89.3–100% |

![配对仿真成功率与失败原因](figures/04-paired-insertion.png)

![种子 1000 的主视角、腕部视角及几何控制器插入后画面](figures/05-fixture-views.png)

在线 TD3 从离线残差演员初始化。24 个训练回合、904 个控制步产生 531 次双 critic 更新和 265 次演员更新。训练和评估种子互斥。保持原位和立即松开两个负控制均为 0/32。模型在本场景中尚未展现插入能力。场景使用简化刚体、固定持握和零重力近似，自由抓取、脱手后保持及实机插入仍待测量。[逐回合证据](evidence/sim/) · [在线演员权重](models/sim-td3.pt)

### 外部基准的覆盖范围

在第二套插接环境中，SAPIEN 加载 RoboTwin 的 PiPER URDF，实时渲染双相机并执行相同的 32 个独立初态。基座、LoRA、RL Token 均为 **0/32**。LoRA 提前松开 13 次、超时 19 次，RL Token 提前松开 11 次、超时 21 次。特权 IK 对照为 **6/32**，保留所有初态计算成功率。两个负控制均为 0/32。这是自建任务的跨引擎试验。[逐回合记录](evidence/sim/twin-transfer/)

![MuJoCo 与 SAPIEN 的插接成功率及区间](figures/06-engine-comparison.png)

| 环境 | 已执行 | 判定 |
| --- | --- | --- |
| RoboDojo `plug_in_charger` | 官方任务的深度、包含、朝向和双臂回位判据；165 个官方复位布局 | 5/5 已知状态符合预期，165/165 初态均未达到插入几何条件。公开配置为双 ARX X5。 |
| RoboTwin 2.0 | 官方 SAPIEN 渲染冒烟、PiPER URDF 关节跟踪、`press_stapler` 接触判定和 `place_object_stand` 放置判定 | 两次相同复位后八关节终态一致，6/6 接触及放置案例符合预期。 |

![Isaac Sim 实际渲染的充电头与白色插排初态](figures/07-robodojo-isaac.png)

Isaac Sim 5.1 官方兼容性检查通过。RoboDojo 安装检查 14 项通过、3 项独立策略服务检查跳过、0 项失败。原生场景完成 50 次显式物理步进并输出 320×240 RGB。[安装检查](evidence/sim/dojo-install-check.json) · [物理步进与相机记录](evidence/sim/dojo-scene.json)

官方任务类使用布局 0、1、2，各复位后执行 50 次空动作物理步进，奖励与评分均为零。充电头平面位置与朝向都未满足条件，双臂回位成立。CuRobo 规划器使用 CUDA，官方 NumPy 奖励解析器使用 CPU 位姿接口。[三次原生运行结果](evidence/sim/dojo-native.json)

外部基准尚无本策略的官方整任务得分。[基准运行状态](evidence/sim/external-status.json) · [官方判据测试](server/piper-pi05/sim/benchmark_checks.py)

仓库已收录 10 个训练后的 Rank 32 适配器张量、归一化统计、192 维 RL Token、离线残差头和在线 TD3 演员。可按 SHA-256 逐文件核验。完整 Orbax 检查点保存在下方服务器路径。[模型文件与摘要](models/)

### 录像上的离线实验

| 工作 | 结果 |
| --- | --- |
| OpenPI 配置 | JAX 0.5.3 在 RTX 4090 D 上运行。16 个官方权重文件已校验。HTTP 200，两次 WebSocket 推理返回 `10×7` 有限动作，耗时 51.975 s 和 0.091 s。 |
| 对齐与增广 | 2,269 行原始记录，1,985 行对齐监督样本，20 个有效连续段，1,811 个十步原始动作窗。四条源录制各生成十个视觉版本，共 40 个版本。 |
| 原始组与增广组 | Rank 32，各 200 步，归一化动作 MAE 分别为 0.6022 和 0.6092。固定留出录像上，首轮增广组误差略高。 |
| 延长训练 | 从原始组继续 600 步，微批 4。归一化动作 MAE 为 0.2601，较原始组 200 步下降约 57%，较未微调基座 0.6562 下降约 60%。 |
| GPU 采样 | 续训优化阶段 243 个 1 秒采样。均值 98.9%，中位数 100%，234 个样本达到 90%，活跃区间峰值显存 8,611 MiB。 |
| RL Token 与残差 | 96 个训练窗和 32 个验证窗。冻结参考策略与残差行为克隆的归一化 MAE 为 0.2784 和 0.2602。关节 MAE 下降，夹爪 MAE 略升。 |
| 在线强化学习 | 已在自建 MuJoCo 近孔插接场景完成，见上方配对结果。 |

首轮按原始录制分组，最后一条原始录像留出验证。上述误差为开放环动作预测与记录命令之间的差异。模型选择使用这一条留出录像，两套仿真的闭环结果列于上表。跨采集批次泛化和实机成功率仍待验证。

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

三维图展示示教中记录的末端反馈。当前仿真的终止原因、末端插深和训练损失见逐回合记录。实机接触力与插接成功率尚待独立验证。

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

复现闭环对照时在服务器项目的 `sim/` 内按顺序执行下列命令。评估脚本会按已存在的种子续跑，重新训练后应使用新的评估目录。运行依赖已有 LoRA 与 RL Token 权重、MuJoCo 4.0.1、可用的 EGL、JAX CUDA 和 PyTorch CUDA。

```bash
cd /root/autodl-tmp/aitachi-arms/sim
for mode in controls train base lora bc rl; do
  ../../openpi05/.venv312/bin/python experiment.py "$mode" || exit 1
done
```


### 下一轮训练的对照方案

1. 以原始录像为分组单元做四折留一交叉验证。每折仅对训练来源生成同步双视角增广，原始验证片保持不变。原片、时间索引、动作窗口与增广随机种子共享可追溯标识。分别标注持握、对孔、推进、释放，遇到遮挡保留未知标签。
2. 固定 rank 32、更新步数、有效批量和采样窗口，对照原片训练、仅光度增广、光度增广加阶段均衡采样。每组以三个独立训练种子重复。分别报告各阶段关节误差、持握阶段错误张开率和模型间的配对差异。
3. 冻结同一 LoRA 检查点，比较离线残差、在线 TD3、无 token 残差和带成功示范回放的 TD3。各组使用相同环境交互预算，分开记录示范与在线产生的成功数。课程依次扩大横向、角度和轴向误差，只使用训练种子调参。
4. 最终评估每个引擎至少 100 个新初态，各策略复用初态且关闭探索噪声，锁定奖励和成功阈值。按回合记录深度、侧向误差、松手、超时和三步稳定成功率，给出 Wilson 区间和配对差值区间。真机验收单列物理插深、释放后保持与力限，须有独立实测数据。

### 服务器镜像测速

对同一 Ubuntu 软件索引请求前 8 MiB，各进行三次单连接 HTTPS 下载，六次均返回 HTTP 206。清华 TUNA 吞吐中位数 6.65 MiB/s，华为云 13.80 MiB/s，含建连时间。该结果描述服务器到镜像的下载路径。[原始采样](evidence/sim/mirror-speed.csv)

在 RoboDojo 环境中已安装 Isaac Sim 5.1、IsaacLab 和 CuRobo。任务资产初始化后，先在官方仓库执行 `python utils/update_embodiment_config_path.py`，再用该环境的 Python 调用 `dojo_native.py <官方仓库路径> <输出JSON路径>`。无窗口服务器使用 NVIDIA Vulkan ICD，系统库含 libglu1-mesa、libxt6。步骤和版本见 [安装脚本](server/piper-pi05/sim/finish_dojo.sh) 和 [来源清单](references.md)。
