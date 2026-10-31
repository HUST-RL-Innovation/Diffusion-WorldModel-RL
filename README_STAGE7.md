# Stage7 — DreamerV1-lite 与 MountainCar 闭环

> **Stage7.1 更正**：旧 Dreamer 实现的 critic 在 `no_grad` 中计算，未训练；旧 nominal -144.2 不能作为想象学习证据。修正后 Dreamer+BC prior nominal -156.0，无 BC prior -1297.5；详见 `STAGE71_RESULTS.md`。

本阶段补两件事：

1. 在 Stage6.5 RSSM 上补 **DreamerV1-lite** 的 latent imagination actor-critic；
2. 给第二任务 MountainCar 补 **离线 SAC + ensemble 世界模型 + trust-region planner** 闭环。

## 为什么选 V1，而不是 V2/V3

- **V1**：连续高斯 latent、RSSM、latent imagination + value baseline。Stage6.5 已有连续 RSSM，改造成本最低，足以补上“潜空间想象训练”这一环。
- **V2**：离散 latent + KL balancing，需要重写 RSSM/损失/采样，收益不确定。
- **V3**：symlog/two-hot、robust normalization、更多稳定技巧；对 Pendulum 是过度工程。

因此本阶段实现的是 **DreamerV1-lite**：不是完整 DreamerV3，也不是从零训练世界模型，而是：

```text
Stage6.5 预训练 RSSM（冻结）
+ latent BC 行为先验（actor 初始化）
+ 1500 步 latent imagination actor-critic
```

## DreamerV1-lite 结果（3 seeds × 100 episodes）

| task | Dreamer | SAC | MLP BC |
|---|---:|---:|---:|
| nominal | **-144.2** | -144.3 | -148.4 |
| mass 1.5 | -241.2 | -191.2 | -217.3 |
| length 0.8 | -123.4 | -126.7 | -128.7 |
| gravity 12 | -551.3 | -181.6 | -790.9 |
| noise 0.05 | -144.8 | -145.1 | -149.1 |
| delay 1 | -155.7 | -149.9 | -152.9 |

结论：

- **nominal 与 SAC 持平**（-144.2 vs -144.3），说明 RSSM latent 确实可以支撑 actor-critic；
- mass/gravity OOD 仍退化，尤其 gravity；
- 这是“预训练 RSSM + 行为先验”的 DreamerV1-lite，不是从零 Dreamer，也不是 V2/V3。

## MountainCar 闭环（3 seeds × 50 episodes）

| policy | mean | success |
|---|---:|---:|
| 专家 heuristic | 88.9 | 100% |
| 离线 SAC（CQL-inspired） | **90.8** | **100%** |
| MLP BC | 89.4 | 100% |
| Diffusion BC | -43.7 | 0% |
| WM + SAC planner（trust 0.25） | **90.6** | **99%** |
| WM + Diffusion planner（trust 0.25） | -9.8 | 0% |

结论：

- 第二任务现在有完整闭环：**离线 SAC 教师 → ensemble 世界模型 → trust-region planner**；
- planner_sac 与 SAC 基本持平（90.6 vs 90.8），说明规划器在强底座上不退化；
- Diffusion BC/Planner 在 MountainCar 上失败，说明扩散策略需要 value/planning 选择，且近确定性双模态数据上 MLP BC 更合适。

## 复现

```bash
python scripts/stage68_make_dreamer_configs.py
python scripts/stage68_make_mc_configs.py

# DreamerV1-lite
python scripts/stage68_train_dreamer.py --config configs/stage68_dreamer_s43.yaml --device cuda
python scripts/stage68_eval_dreamer.py --seeds 43,44,45 --episodes 100 --device cpu

# MountainCar 闭环
python scripts/train_hybrid.py --mode offline --config configs/stage68_mc_sac_s43.yaml \
  --seed 43 --run-name mc_sac_s43 --offline-updates 6000 --warmup-updates 1000 --device cuda
python scripts/stage5_train_model.py --config configs/stage68_mc_world_s43.yaml --device cuda
python scripts/stage68_eval_mc.py --seeds 43,44,45 --episodes 50 --planner-trust 0.25 --device cpu
```

结果：`docs/results/stage68/`。
