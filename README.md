# Diffusion-WorldModel-RL — 结项版本

## Stage 11 实验记录

本分支包含截至 Stage 11.8 的代码和结果。各阶段依次累积，原始训练归档与模型权重单独保留。

- [Stage 11.8　自适应搜索范围与独立起点复测](STAGE118_RESULTS.md)
- [Stage 11.7　搜索范围、介入时机与模型互换](STAGE117_RESULTS.md)
- [Stage 11.6　局部搜索的方向与介入机制](STAGE116_RESULTS.md)
- [Stage 11.5　局部 FQE 排序跨任务验证](STAGE115_RESULTS.md)
- [Stage 11.4　介入频率、局部排序与评分迁移](STAGE114_RESULTS.md)
- [Stage 11.3　冻结 IQL 的独立 FQE 评分](STAGE113_RESULTS.md)
- [Stage 11.2　候选评分与闭环对照](STAGE112_RESULTS.md)
- [Stage 11.1　Walker2d 同续跑策略分支审计](STAGE111_RESULTS.md)
- [Stage 11.0　Pendulum 目标条件与前瞻步数](STAGE110_RESULTS.md)

本项目为华中科技大学大学生创新训练项目《基于世界模型的扩散式强化学习算法》的完整代码与实验材料。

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
- 时延（CPU，batch=1）：SAC 0.18 ms、diffusion 3.35 ms、planner 6.90 ms、safe 7.10 ms；
  Pendulum 控制周期 50 ms，满足 20 Hz 实时控制。

## 重要结论与边界

- 在 Pendulum 上，SAC 仍是最强策略；扩散/世界模型规划不能超过 SAC，只能接近；
- 训练期 Q/Imagine 没有成为有效信号，anchor 蒸馏是主因；这是负结果，不包装成“Q-guided 成功”；
- trust-region 是尾部风险改进；安全回退把 planner 恢复到 SAC 水平，是安全改进而非性能超越；
- RSSM 提供可用 latent 表征，但预测精度不如观测 ensemble；
- MountainCar 只完成数据/评测脚手架，未训练完整算法；未做 D4RL/真实机器人。

## 分支

```text
stage6.2-gradient-diagnostics
stage6.3-attribution
stage6.4-task-data-eval
stage6.5-latent-world-model
stage6.6-safe-planner-final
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
```

完整报告见 [`FINAL_REPORT.md`](FINAL_REPORT.md) / [`FINAL_REPORT.docx`](FINAL_REPORT.docx)；结果快照见 `docs/results/`；checkpoint 与原始 runs 保留在远程 `checkpoints/`、`runs/`。
