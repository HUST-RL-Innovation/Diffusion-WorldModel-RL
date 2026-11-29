# Diffusion-WorldModel-RL — 结项版本

本项目为华中科技大学大学生创新训练项目《基于世界模型的扩散式强化学习算法》的完整代码与实验材料。

**第一次接触项目？** 先读 [`PROJECT_GUIDE_从零理解.md`](PROJECT_GUIDE_从零理解.md) / [`PROJECT_GUIDE_从零理解.docx`](PROJECT_GUIDE_从零理解.docx)：从 DL/RL/WM 零基础讲起，覆盖每个算法、代码入口、实验结果和专有名词。

## 最终系统

```text
Stage6.4 任务/数据/评测
  ├─ Pendulum nominal + 5 OOD
  ├─ MountainCarContinuous 第二任务接口
  ├─ 数据量 100/50/25% + manifest
  └─ 统一预算/配对 seed/逐 episode 评测

Stage6.5 世界模型
  ├─ 观测空间 5-member bootstrap ensemble
  └─ 潜空间 RSSM (h,z, prior/posterior, decoder, reward)

Stage6.3 训练归因
  ├─ Full / BC-only / Anchor-only / No-anchor / No-Q / No-Imagine
  └─ 结论：anchor 是主因，Q/Imagine 很弱

Stage6.6 规划与安全
  ├─ trust-region world-model planner
  └─ uncertainty-gated SAC fallback
```

## 核心结果

- Pendulum（60000–60099，3 seeds）：SAC **-143.3**，Diffusion RL -264.4，trust planner -218.7；
- 训练归因：`anchor_only` -260.8，`full` -264.0，`bc_only` -367.8；Q/Imagine 无稳定收益；
- 规划：trust region 让 diffusion/world_full 从 -382 提升到 -215，< -500 尾部 30%→3%；
- OOD：重力 12 最强，MLP BC -791、SAC -182；
- 安全回退：final safe ≈ SAC（六任务与 SAC 差约 0），相对 planner +74/+165/+73/+188/+72/+107；
- RSSM：H=1 obs MSE 0.0174，H=40 0.1174；latent probe 状态 R²=0.9998、奖励 0.9984；
- latent BC（val 选择）：nominal -143.5，达到 SAC 水平（-144.3）；
- DreamerV1-lite（Stage7.1 修正 critic）：nominal -156.0；无 BC prior -1297.5；
- Stage7.1 latent BC（val 选择）：nominal -143.5，test 独立；
- 第二任务闭环：离线 SAC 90.8、WM+SAC planner 90.6（99% success）；
- 第二任务 Diffusion：MLP BC 89.4 成功，Diffusion BC -43.7 失败；
- 标准基线：CQL-inspired -152.2；TD3+BC -146.4；
- 潜空间扩散融合：latent diffusion nominal -596.0，负结果；
- 时延（CPU，batch=1）：SAC 0.18 ms、diffusion 3.35 ms、planner 6.90 ms、safe 7.10 ms；
  Pendulum 控制周期 50 ms，满足 20 Hz 实时控制。

## 重要结论与边界

- 在 Pendulum 上，SAC 仍是最强策略；扩散/世界模型规划不能超过 SAC，只能接近；
- 训练期 Q/Imagine 没有成为有效信号，anchor 蒸馏是主因；这是负结果，不包装成“Q-guided 成功”；
- trust-region 是尾部风险改进；安全回退把 planner 恢复到 SAC 水平，是安全改进而非性能超越；
- RSSM 提供可用 latent 表征，latent BC 在 nominal 上达到 SAC 水平，但预测精度不如观测 ensemble；
- DreamerV1-lite 修正 critic 后 nominal -156.0；无 BC prior -1297.5，说明结果主要来自行为先验，不是有效想象学习；
- MountainCar 完成闭环（离线 SAC + ensemble + planner），但 Diffusion 分支失败；
- latent-conditioned diffusion 失败（nominal -596.0），单纯换条件不构成有效融合；
- CQL 是 CQL-inspired，不是严格 CQL；已补 TD3+BC；数据量 50%/25% 没有单调收益；
- 未做 D4RL/真实机器人。

## 分支

```text
stage6.2-gradient-diagnostics
stage6.3-attribution
stage6.4-task-data-eval
stage6.5-latent-world-model
stage6.6-safe-planner-final
stage6.7-second-task-latent
stage7-dreamer-mc-closed-loop
stage7.1-corrected-experiments
stage7.2-7.3-fusion-baselines
```

## 快速复现

```bash
# 模块1：数据/评测
python scripts/stage64_build_data.py --task all
python scripts/stage64_evaluate.py \
  --tasks pendulum,pendulum_mass15,pendulum_length08,pendulum_gravity12,pendulum_noise005,pendulum_delay1 \
  --policies random,zero,heuristic,mlp_bc,sac,diffusion_bc,diffusion_rl,planner \
  --seeds 43,44,45 --episodes 50 --device cpu

# 模块2：RSSM
python scripts/stage65_make_configs_v2.py
python scripts/stage65_train.py --config configs/stage65_rssm_v2_quality_100_s43.yaml --device cpu
python scripts/stage65_evaluate.py --checkpoint checkpoints/stage65_v2/rssm_quality_100_s43.pt \
  --test-data data/stage64/pendulum/quality_100/test.npz --windows 100 --horizon 40 --device cpu

# 模块5：安全回退
python scripts/stage66_safe_planner.py \
  --tasks pendulum,pendulum_mass15,pendulum_length08,pendulum_gravity12,pendulum_noise005,pendulum_delay1 \
  --seeds 43,44,45 --episodes 100 --seed-start 120000 --thresholds 0.002 --device cpu
python scripts/stage66_aggregate.py --out runs/stage66/analysis_final
python scripts/stage66_latency.py --device cpu --repeats 100

# 第二任务 + latent BC
python scripts/stage67_build_mountaincar_expert.py
python scripts/stage67_make_configs.py
python scripts/stage67_latent_bc.py --train-latents runs/stage65_v2/latents/quality_100/s43_train_state.npz \
  --test-latents runs/stage65_v2/latents/quality_100/s43_test_state.npz \
  --out checkpoints/stage67/latent_bc_s43.pt --seed 43 --steps 8000 --device cpu
python scripts/stage67_latent_eval.py --seeds 43,44,45 --episodes 100 --device cpu

# Stage7：DreamerV1-lite + MountainCar 闭环
python scripts/stage68_make_dreamer_configs.py
python scripts/stage68_train_dreamer.py --config configs/stage68_dreamer_s43.yaml --device cuda
python scripts/stage68_eval_dreamer.py --seeds 43,44,45 --episodes 100 --device cpu
python scripts/stage68_make_mc_configs.py
python scripts/train_hybrid.py --mode offline --config configs/stage68_mc_sac_s43.yaml \
  --seed 43 --run-name mc_sac_s43 --offline-updates 6000 --warmup-updates 1000 --device cuda
python scripts/stage5_train_model.py --config configs/stage68_mc_world_s43.yaml --device cuda
python scripts/stage68_eval_mc.py --seeds 43,44,45 --episodes 50 --planner-trust 0.25 --device cpu
```

完整报告见 [`FINAL_REPORT.md`](FINAL_REPORT.md) / [`FINAL_REPORT.docx`](FINAL_REPORT.docx)；结果快照见 `docs/results/`；checkpoint 与原始 runs 保留在远程 `checkpoints/`、`runs/`。
