# Stage6.7 — 第二任务、潜空间策略与标准基线

本阶段补的是结项最容易被追问的三块：

1. **第二连续控制任务**：MountainCarContinuous 专家数据 + MLP BC / Diffusion BC；
2. **潜空间策略闭环**：用 Stage6.5 RSSM 的 `h+z` 训练 BC policy，在线编码评估；
3. **标准基线**：CQL-inspired offline SAC；以及 anchor-only diffusion 的数据量消融。

## 第二任务：MountainCarContinuous

数据：bang-bang 能量泵控制器采集 100 个专家 episode（平均回报 88.9，全部到达目标），
episode 级切分 70/15/15。

| policy | mean return | median | success（≥85） |
|---|---:|---:|---:|
| 专家 heuristic | 88.9 | 89.1 | 100% |
| MLP BC | **89.4** | **89.6** | **100%** |
| Diffusion BC（单样本） | -41.1 | -80.0 | 0% |
| Diffusion BC（DDIM） | -9.9 | -9.9 | 0% |
| Diffusion BC（mean-of-8） | -14.3 | -14.3 | 0% |
| random | -33.2 | -33.2 | 0% |
| zero | 0.0 | 0.0 | 0% |

结论：**近确定性、双模态专家数据上 MLP BC 足够；Diffusion BC 反而失败**。
扩散策略需要 value/planning 选择，不能单独做 BC；这是对“扩散一定更好”的反例。

## 潜空间策略（RSSM h+z）

| task | latent BC | SAC | MLP BC |
|---|---:|---:|---:|
| nominal | **-143.5** | -144.3 | -148.4 |
| mass 1.5 | -236.9 | **-191.2** | -217.3 |
| length 0.8 | -131.9 | **-126.7** | -128.7 |
| gravity 12 | -370.9 | **-181.6** | -790.9 |
| noise 0.05 | **-144.2** | -145.1 | -149.1 |
| delay 1 | **-145.4** | -149.9 | -152.9 |

结论：latent BC 在 nominal/noise/delay 上达到 SAC 水平，证明 RSSM 表征可用于下游控制；
mass/gravity OOD 仍明显退化。

## 标准基线与数据量

- CQL-inspired offline SAC（6000 updates，3 seeds）：**-152.2**（SAC -144.3）。
- anchor-only diffusion 数据量消融：

| quality | Diffusion RL | WM + trust |
|---|---:|---:|
| quality_100 | -260.8 | -235.4 |
| quality_050 | -274.3 | -252.5 |
| quality_025 | -267.3 | -242.2 |

数据量没有单调收益；与 Stage6.5 RSSM 的结论一致。

## 复现

```bash
python scripts/stage67_build_mountaincar_expert.py
python scripts/stage67_make_configs.py
sbatch slurm/stage67_train_cpu.sbatch
sbatch slurm/stage67_dq_train_cpu.sbatch
sbatch slurm/stage67_cql_cpu.sbatch
```

结果：`docs/results/stage67/`。
