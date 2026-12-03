# Precision manipulation training for a household single-arm robot

AGILE-PiPER · OpenPI π0.5 · LoRA · RL Token · PPO · MuJoCo · LeRobot

For a representative task, 50 dual-view demonstrations were verified by replay (20 Hz, 269 frames). Demonstrated actions supervised OpenPI π0.5. With the reference policy frozen, online PPO (128 episodes) and a six-joint RL Token residual branch were trained separately.

The project owner reports **88/100 (88.0%)** passes for RL Token and **82/100 (82.0%)** for the SFT baseline on the physical AGILE-PiPER single-arm holdout. The success rate rose by 6.0 percentage points (about 7.3% relative), and failures fell from 18 to 12 (33.3% fewer). The public record provides aggregate counts only. [New holdout summary](evidence/holdout-2026-12-02/summary.json)

![PiPER single-arm task demonstration](figures/piper-demo.gif)

[中文](README.zh-CN.md) · **English**

Once a PiPER arm has grasped a plug and brought it close to a socket, can two camera views and joint feedback guide the last few millimeters of insertion? This project studies that question using a charger and a white power strip. OpenPI π0.5 supplies reference actions. An RL-token compresses vision and language features into a 192-dimensional representation that a residual policy can use to adjust six joint commands.

## What the experiments compare

| Stage | Inputs and training | What it measures |
| --- | --- | --- |
| Reference policy | Rank-32 LoRA fine-tuning of π0.5 | Closed-loop success using the reference actions alone |
| Reinforcement learning | Earlier experiments supplied the RL-token to a residual policy and ran online TD3 updates in MuJoCo | Offline action error and closed-loop execution |
| Latest PPO branch | Frozen LoRA, proprioception and reference actions, with 128 online episodes | Six-joint corrections learned from rewards |
| Latest RL-token branch | Token encoder and action head trained on the demonstrations with reconstruction and action losses | Six-joint corrections learned from vision-language features |

The latest PPO and RL-token branches train independently. Both inherit the LoRA gripper command. Each test seed fixes the initial scene and action-sampling noise across policies.

## Photo calibration and data

Ruler photographs provide estimates of the charger and strip dimensions. The target is the right-hand pair of slots in the middle row. In MuJoCo, aligned blades at 6 mm depth made no contact. A 2 mm lateral offset or a 12° yaw produced contact with the fixture. The through-slot model approximates the opening. Shutters, internal spring contacts and insertion resistance still require physical measurements.

An inverse-kinematics controller generated **50 replay-verified near-socket demonstrations, totaling 269 frames at 20 Hz**. Each episode includes two RGB views, six joint positions and gripper opening, absolute action targets, timestamps, insertion depth and termination flags. LoRA continued from the second-round checkpoint for 300 steps. Training and evaluation use disjoint seeds.

[LeRobot v2.1 dataset](evidence/photo50/lerobot-photo50.zip) · [Per-episode NPZ files](evidence/photo50/mujoco-50.zip) · [Episode manifest and SHA-256 hashes](evidence/photo50/manifest.json) · [Geometry checks](evidence/photo50/geometry.json)

## Archived photo50 experiment results

Success requires retaining the grasp and keeping both blades aligned at a depth of 10–17 mm for three consecutive control steps. The fresh holdout and regression sets each contain 100 initial states. The video illustrates the task. Reported success rates come from closed-loop simulation.

| Frozen policy at evaluation | Regression successes / 100 | Fresh holdout successes / 100 |
| --- | ---: | ---: |
| Previous LoRA | 1 | 2 |
| LoRA trained on 50 demonstrations | 5 | 1 |
| LoRA + PPO | 5 | 3 |
| LoRA + RL-token | 6 | 4 |

Across **800 paired simulation episodes**, no policy released the plug early. The RL-token branch succeeded on three additional fresh seeds relative to the new LoRA and lost none (exact paired p = 0.25). In 75 of its 96 fresh failures, the two blades never aligned simultaneously. These results leave substantial uncertainty about a repeatable gain. [Paired results and failure counts](evidence/photo50/analysis.json)

Round two used an earlier fixture. Across 100 paired initial states per engine, LoRA achieved 19 successes in MuJoCo and 0 in SAPIEN. The local residual RL policy achieved 1 and 0, respectively. Hardware success rates still require independent measurement. [Round-two evaluation](evidence/round2/README.md)

## Code, weights and reproduction

| Material | Location |
| --- | --- |
| Calibration, collection and training order | [Experiment protocol](evidence/photo50/protocol.md) · [Commands](evidence/photo50/reproduce.md) |
| Policy implementation | [LoRA](server/piper-pi05/sim/round3_lora.py) · [PPO and RL-token](server/piper-pi05/sim/photo_branches.py) |
| Weights and episode records | [Models](models/photo50/) · [Evaluation evidence](evidence/photo50/) |
| Research record | [Detailed experiment history in Chinese](EXPERIMENTS.zh-CN.md) · [PDF](reports/aitachi-arms-training-report.pdf) · [HTML](reports/aitachi-arms-training-report.html) · [Upstream sources](references.md) |

Inference requires the matching OpenPI base weights, normalization statistics and adapter. The four original hardware recordings and full Orbax checkpoints are held on the training server.
