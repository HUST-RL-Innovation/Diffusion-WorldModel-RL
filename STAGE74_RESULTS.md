# Stage7.4：LunarLanderContinuous-v3 多维动作任务

## 为什么加这个任务

中期检查指出“系统验证主要覆盖两个低维任务，仍缺多维动作和更复杂任务”。  
LunarLanderContinuous-v3 的动作为 **2 维连续推力**，观测 8 维，正好补这一缺口。

## 设置

```text
SAC teacher：150k 环境步，best eval return 253.96
数据：100 个 SAC episode，平均回报 233.08
划分：70/15/15，episode 级
下游：MLP BC / Diffusion BC / TD3+BC，各 3 seeds
评估：50 episodes × 3 seeds，success = return >= 200
```

## 结果

| policy | mean return | success |
|---|---:|---:|
| SAC（best checkpoint，确定性评估） | 216.4 | 88% |
| MLP BC | **237.0** | **91%** |
| Diffusion BC | -43.1 | 0% |
| TD3+BC | **248.7** | **95%** |

分 seed：

| policy | s43 | s44 | s45 |
|---|---:|---:|---:|
| SAC | 216.4 | 216.4 | 216.4 |
| MLP BC | 233.5 | 236.4 | 241.1 |
| TD3+BC | 251.9 | 242.5 | 251.7 |
| Diffusion BC | -52.8 | -44.8 | -31.8 |

## 解释

- **MLP BC / TD3+BC 在 LunarLander 上超过了 SAC 的确定性评估**（237.0/248.7 vs 216.4）。
- 这不矛盾：SAC 数据是用随机策略采的（数据平均回报 233.08），而 SAC teacher 评估是确定性的（216.4）；BC 学到了随机数据的条件均值，TD3+BC 进一步做了 Q 改进。
- 这也说明“SAC 数据做离线训练不可能超过 SAC”只在 **纯 BC + 同一确定性教师** 的意义上成立；在多维任务/随机数据上，BC/TD3+BC 可以超过确定性 SAC 的评估。
- Diffusion BC 仍然失败（-43.1，0%），与 MountainCar/Pendulum 的结论一致：扩散候选需要 value/planning 选择，单独 BC 不稳定。

## 复现

```bash
# 1) SAC teacher
python scripts/train_sac.py --config configs/stage74_sac_lunar_s43.yaml --device cpu

# 2) 采集数据
python scripts/stage74_collect_lunar.py

# 3) 下游训练（MLP BC / Diffusion / TD3+BC）
python scripts/stage74_make_configs.py
# slurm/stage74_train_cpu.sbatch（9 个子任务）

# 4) 评估
# slurm/stage74_eval_cpu.sbatch
```
