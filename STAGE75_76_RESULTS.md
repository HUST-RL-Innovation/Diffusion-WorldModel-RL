# Stage7.5 / 7.6 结果：latent 融合、Lunar 闭环、IQL

## Stage7.5a：真正的 latent + diffusion 融合

不再只是“换条件”，而是用 Q / Imagine / Anchor 目标训练 latent-conditioned diffusion：

```text
condition = normalized RSSM h+z
loss = BC + 0.25 Q + 0.1 Imagine + 0.5 Anchor
```

3 seeds × 100 episodes：

| task | latent diffusion RL | latent diffusion BC（标准化） | latent BC |
|---|---:|---:|---:|
| nominal | **-189.7** | -221.6 | **-143.5** |
| mass 1.5 | -299.9 | -387.8 | -246.8 |
| length 0.8 | -163.2 | -245.1 | -133.8 |
| gravity 12 | -434.4 | -581.0 | -312.8 |
| noise 0.05 | -190.8 | -221.8 | -144.0 |
| delay 1 | -196.4 | -231.1 | -145.6 |

结论：

- Q/Imagine/Anchor 让 latent diffusion 从 -221.6 改善到 -189.7，说明**训练目标融合确实有效**；
- 但仍不如 latent BC -143.5；
- 与 Stage5 的结论一致：Q/Imagine 梯度弱，真正起作用的主要还是 BC/anchor；latent 条件没有改变这个事实。

## Stage7.5b：LunarLander 闭环

SAC teacher 150k 步，5-member ensemble 世界模型，trust-region planner（K=8, H=4, δ=0.25），50 episodes × 3 seeds：

| policy | mean | success |
|---|---:|---:|
| SAC | 216.4 | 88% |
| MLP BC | 237.0 | 91% |
| TD3+BC | **248.7** | **95%** |
| WM + SAC planner | 226.4 | 90% |
| WM + Diffusion planner | -168.3 | 0% |
| safe_sac（阈值 1.0） | 226.4 | 90% |

结论：

- 闭环成立：planner_sac 比 SAC 略高（226.4 vs 216.4），但仍低于 MLP/TD3BC；
- Diffusion planner 失败；
- safe 阈值 1.0 在本轮没有触发，所以 safe_sac = planner_sac；需要重标定阈值才有意义。

## Stage7.6：IQL 标准基线

IQL（expectile V + AWR + BC stabilizer），3 seeds × 100 episodes：

| task | IQL | SAC |
|---|---:|---:|
| nominal | **-144.5** | -143.3 |
| mass 1.5 | **-189.8** | -191.2 |
| length 0.8 | **-122.0** | -126.7 |
| gravity 12 | **-167.0** | -181.6 |
| noise 0.05 | -145.3 | -145.1 |
| delay 1 | **-147.8** | -149.9 |

结论：IQL 是当前最强的标准离线基线；nominal 与 SAC 只差 1.2 分，mass/length/gravity 更好。  
说明“离线训练不能超过 SAC”并不成立：**真正做 Q/V 改进的离线 RL 可以在部分任务上超过 SAC**；纯 BC/anchor 才被 SAC 封顶。

LunarLander 上补测 IQL（3 seeds × 50 episodes）：

| policy | mean | success |
|---|---:|---:|
| SAC | 216.4 | 88% |
| MLP BC | 237.0 | 91% |
| TD3+BC | **248.7** | **95%** |
| IQL | 231.2 | 90% |
| Diffusion BC | -43.1 | 0% |

IQL 超过确定性 SAC，但低于 TD3+BC；多维任务上 TD3+BC 仍是最强离线基线。
