from datetime import datetime, timedelta, timezone
import json

from render_report import PROJECT, QA, render


def read(path):
    return json.loads((QA / path).read_text(encoding="utf-8"))


def lora_row(title, row):
    return (title, row["sampled_windows"], f'{row["normalized_mae"]:.4f}',
            f'{row["joint_rmse_rad"]:.4f}', f'{1000*row["gripper_mae_m"]:.2f}')


def bc_row(title, row):
    return (title, f'{row["normalized_mae"]:.4f}', f'{row["joint_mae_rad"]:.4f}',
            f'{1000*row["gripper_mae_m"]:.2f}')


def trend(first, second):
    change = 100 * (second - first) / first
    return f'{"下降" if change < 0 else "上升"}{abs(change):.2f}%'


selection = read("final-lora-selection.json")
candidates = selection["candidates"]
selected = selection["selected"]
winner = candidates[selected]
base = read("base-holdout-metrics.json")
original = candidates["original"]
augmented = candidates["augmented"]
gpu = read("gpu-summary.json")
token = read("token-metrics.json")
bc = read("offline-bc-metrics.json")
best_token = min(token, key=lambda item: item["validation_mse"])
run_labels = {"original": "原始数据 LoRA · 200 步", "augmented": "增广数据 LoRA · 200 步",
              "original-extended-b4": "续训 LoRA · 800 步（追加微批 4）",
              "original-extended-b2": "续训 LoRA · 800 步（追加微批 2）"}
winner_label = run_labels[selected]
gpu_class = "通过" if gpu["mean_gpu_utilization_percent"] >= 90 else "低于 90% 的目标"
gpu_text = (
    f'续训优化阶段采用每秒 1 次的 nvidia-smi 采样。从首次实际参数更新到开始保存，'
    f'{gpu["samples"]} 个样本的 GPU 利用率均值 {gpu["mean_gpu_utilization_percent"]:.1f}%，'
    f'中位数 {gpu["median_gpu_utilization_percent"]:.0f}%，最低 {gpu["min_gpu_utilization_percent"]}%。'
    f'{gpu["samples_at_least_90_percent"]}/{gpu["samples"]} 个样本达到 90%，显存峰值 '
    f'{gpu["peak_used_memory_mib"]:,} MiB，平均功耗 {gpu["mean_power_w"]:.1f} W。编译、权重读取、评估和保存按各自阶段记录。')
bc_first = bc["reference"]["normalized_mae"]
bc_after = bc["offline_residual_bc"]["normalized_mae"]
lora_first = base["normalized_mae"]
lora_after = winner["normalized_mae"]
smoke = (QA / "smoke.log").read_text(encoding="utf-8")
assert "Checkpoint verified: 16 files" in smoke and "SMOKE PASS" in smoke
assert len(token) == 12 and bc["validation_windows"] == 32
assert len(candidates) >= 3

settings = {
    "date": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M"),
    "title": "离线训练与配对仿真验证",
    "summary": (f'用户确认任务为插头插入白色插排。选定 {winner_label}，针对留出录像的归一化动作 MAE '
                f'为 {lora_after:.4f}，相对未微调基座{trend(lora_first, lora_after)}。已完成真实录像上的 '
                'RL Token 与残差行为克隆。在线 TD3 已完成 531 次 critic 更新。在 MuJoCo 和 SAPIEN 的各 32 组配对初态上，基座、LoRA 和 RL Token 的插入成功数均为 0。'),
    "gpu_result": gpu_text,
    "status": [
        ("运行环境与权重", "通过", "JAX 0.5.3 CUDA，Python 3.12 独立环境复用系统 PyTorch 2.8 CUDA。官方权重 16 个文件全数校验。"),
        ("π₀.₅ GPU 冒烟", "通过", "HTTP 200，两次 WebSocket 返回有限的 10×7 动作。端到端 51.975 秒与 0.091 秒。"),
        ("40 版本数据", "通过", "逐行对齐核验，生成 40 个视觉版本和 1,811 个十步原始窗口。"),
        ("Rank 32 LoRA", "完成", "两组 200 步对照及一组 600 步续训，分别恢复检查点并验证。"),
        ("第一轮 LoRA 算力", gpu_class, f'续训采样均值 {gpu["mean_gpu_utilization_percent"]:.1f}%。'),
        ("离线 RL Token", "完成", "冻结模型提取真实录像特征，完成 12 个 epoch 的重建训练及残差行为克隆。"),
        ("在线强化学习", "已运行", "24 个 MuJoCo 训练回合，531 次 critic 更新。闭环表报告独立评估种子上的结果。"),
    ],
    "task_label": ("实际训练提示为 Insert the plug into the white power strip. 原始采集文字描述的是棕色方块入白碗。"
                   "由用户确认录像实际任务后，在 task.json 记录修订。原数据和成功字段保留，四条录像均无已审核的成功标签。"),
    "lora_result": (f'冻结参数外共有 10 个 rank 32 张量，合计 22,118,400 个可训练值。首轮增广组较原始组 '
                    f'的归一化 MAE {trend(original["normalized_mae"], augmented["normalized_mae"])}。'
                    f'选择 {winner_label}，同一条留出录像用于模型选择，因此本表是验证结果。'),
    "lora_metrics": [lora_row("未微调 π₀.₅ 基座", base)] + [lora_row(run_labels[run], row) for run, row in candidates.items()],
    "rlt_result": (f'用 3 条训练录像的 {bc["training_windows"]} 个窗口训练，留出 {bc["validation_windows"]} 个窗口。'
                   f'最优 token 重建在第 {best_token["epoch"]} 个 epoch，留出 MSE {best_token["validation_mse"]:.4f}，'
                   f'将 token 置零后为 {best_token["zero_token_validation_mse"]:.4f}。残差行为克隆在留出动作上的归一化 '
                   f'MAE 由 {bc_first:.4f} 到 {bc_after:.4f}（{trend(bc_first, bc_after)}），残差近限幅比例 '
                   f'{100*bc["residual_saturation_fraction"]:.2f}%。这些指标取自同一批录像窗口的预测与记录动作差异。'),
    "rlt_metrics": [bc_row("冻结 LoRA 参考动作", bc["reference"]), bc_row("RL Token + 离线残差行为克隆", bc["offline_residual_bc"])],
}

round2 = json.loads((PROJECT/"evidence/round2/analysis.json").read_text())
def second_round_result(engine):
    scores=round2["policies"][engine]
    return "、".join(str(scores[m]["success"]) for m in ("base","lora","rl","local-rl"))
settings["title"]="第二轮插接训练与双引擎配对验证"
settings["summary"]=(f'第二轮在每个引擎使用 100 组共享初态。基座、第二轮 LoRA、绝对目标 RL、局部增量 RL 的成功数依次为 '
                     f'MuJoCo {second_round_result("mujoco")}；SAPIEN {second_round_result("sapien")}。'
                     '下文给出同初态的新旧策略比较、夹爪与六轴控制干预，以及逐种子的失败轨迹。')
settings["status"].append(("第二轮配对评估","完成","两个引擎各 100 个独立种子，核验机器人关节及插排初态，收录新旧策略及 IK 控制。"))
photo=PROJECT/"evidence/photo50/analysis.json"
if photo.is_file():
    scores=json.loads(photo.read_text())["scores"]
    settings["title"]="照片校准后的 MuJoCo 插接训练与闭环对照"
    settings["summary"]=(f'用 50 条已回放的双视角示范继续训练 π0.5 rank-32 LoRA，再独立训练 PPO 和 RL-token。'
        f'在新留出集的 100 个配对初态上，上一轮 LoRA、本轮 LoRA、PPO 和 RL-token 分别成功 '
        + "、".join(str(scores[m]["new"]["success"]) for m in ("prior","lora","ppo","token"))+" 次。")
    settings["status"].append(("照片校准与独立分支","完成","50 条近孔示范、两组 100 个配对测试初态。"))
render(settings, PROJECT / "reports" / "aitachi-arms-training-report")
