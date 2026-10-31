# Stage7.1 修正实验结果

本文件记录在 EPIC A100 上对评审问题 **第 3 条（Dreamer critic 梯度）** 与 **第 4 条（latent BC 用测试集选模型）** 的修正实验。

## 运行位置

```text
代码/数据/权重：
/workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL
运行结果/日志：
/workspace/runs/EPIC-RL/zhoujiaqi/stage71
Python：
/workspace/envs/EPIC-RL/epic_rl/bin/python
```

`/workspace/runs/individual` 不可写，因此使用可写的 `EPIC-RL` 组目录；`/workspace` 是 RAID0，无备份，重要结果需另存。

## 修正 1：Dreamer critic 梯度

原实现中 `value` 在 `torch.no_grad()` 内计算，`critic_loss.requires_grad == False`，critic 没有训练。  
修正后保留 value 图，只对 actor 的 baseline 做 detach；新增测试 `test_reinforce_critic_has_gradient`。

## 修正 2：latent BC 的 val/test 划分

原实现用 `--test-latents` 选 checkpoint；修正后新增 `--val-latents`：

- val 选 best；
- test 只在最后报告；
- `selection_split=val` 写入 checkpoint。

3 seeds：

| seed | best val MSE | test MSE（独立） |
|---|---:|---:|
| 43 | 0.1169 | 0.1214 |
| 44 | 0.1236 | 0.1243 |
| 45 | 0.1197 | 0.1223 |

## 结果 1：latent BC（val 选择，test 独立）

| task | mean | sd |
|---|---:|---:|
| nominal | -143.5 | 1.1 |
| mass 1.5 | -246.8 | 11.4 |
| length 0.8 | -133.8 | 18.2 |
| gravity 12 | -312.8 | 152.1 |
| noise 0.05 | -144.0 | 1.2 |
| delay 1 | -145.6 | 1.2 |

结论：nominal 与旧结果基本一致（-143.5），说明 val/test 修正没有改变主要结论；gravity 比旧结果略好。

## 结果 2：Dreamer 修正 critic

| task | with BC prior | without BC prior |
|---|---:|---:|
| nominal | -156.0 ± 21.1 | -1297.5 ± 74.2 |
| mass 1.5 | -240.0 ± 22.8 | -1267.8 ± 55.8 |
| length 0.8 | -134.7 ± 20.5 | -1346.3 ± 152.4 |
| gravity 12 | -569.0 ± 297.8 | -1317.6 ± 105.6 |
| noise 0.05 | -155.5 ± 19.3 | -1297.6 ± 73.9 |
| delay 1 | -158.8 ± 21.6 | -1301.5 ± 71.3 |

结论：

1. 修正 critic 后，Dreamer with BC prior 的 nominal 是 **-156.0**，比旧实现的 -144.2 更差，也差于 latent BC -143.5；
2. 没有 BC prior 时，Dreamer 直接崩到约 **-1300**；
3. 因此，**之前的 Dreamer 结果主要来自 latent BC 行为先验，而不是有效的 latent imagination actor-critic**；修正后仍没有证据表明 imagination 带来正收益。

## 对报告口径的影响

- 不能再写“DreamerV1-lite nominal -144.2，与 SAC 持平”作为有效想象学习的证据；
- 应改为“修正 critic 后，Dreamer+BC prior nominal -156.0；no-BC 控制 -1297.5；当前结果主要归因于行为先验”；
- latent BC 的 val/test 修正可以保留 nominal -143.5 的结论，但需注明选择协议已更正；
- 第 1、2 条负结果不受影响：融合方法仍未稳定超过 SAC。

## 作业

```bash
cd /workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL
sbatch slurm/epic/stage71_export.sbatch
sbatch --dependency=afterok:<export_job> slurm/epic/stage71_latent_bc.sbatch
sbatch slurm/epic/stage71_latent_eval.sbatch
sbatch slurm/epic/stage71_dreamer.sbatch
sbatch slurm/epic/stage71_dreamer_eval.sbatch
```
