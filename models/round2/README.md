# 第二轮 PiPER 插接模型

| 文件 | 内容 | 推理输入及输出 |
| --- | --- | --- |
| `piper-r32.safetensors` | π₀.₅ 动作专家的 10 个 Rank 32 张量，共 22,118,400 个可训练值 | 双相机 RGB、七维状态、任务提示。输出十步绝对关节和夹爪目标，评估每次执行前五步。 |
| `token.pt` | 在成功示范观测上续训的 192 维 token 自编码器 | 取冻结视觉语言前缀的主视角、腕部视角与文本位置，使用有效位掩码。 |
| `actor.pt` | 绝对目标坐标中的 TD3 残差演员 | token、归一化状态及五步 LoRA 参考，输出归一化动作。 |
| `local-actor.pt` | 局部坐标中的 TD3 残差演员 | 相同 token 和 LoRA。六轴按 0.10 rad、夹爪按 0.008 m 缩放。每块以实测状态为原点。 |

训练和推理均沿用上一轮仅用三条训练录像估计的归一化统计。四个文件的 SHA-256 见同目录 `SHA256SUMS`。[归一化统计](../norm_stats.json) · [训练及推理代码](../../server/piper-pi05/sim/round2_trial.py)

服务器完整 Orbax 检查点位于 `/root/autodl-tmp/aitachi-arms/checkpoints/pi05_piper_rank32/round2/399`。该目录含训练状态、参数和数据资产。部分参数分片位于系统盘 `/root/aitachi-round2-shards`，目录内使用符号链接；迁移完整检查点时需复制链接目标。仓库提供适配器和推理头。原始模型和下载方式见项目 README。[完整检查点的文件大小与摘要](../../evidence/round2/checkpoint-check.json)

