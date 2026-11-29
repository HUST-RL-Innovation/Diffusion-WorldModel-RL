# Stage7.7 / 7.8：Lunar safe 阈值重标定 + 更强 latent 融合

## Stage7.7：safe 阈值重标定

在 dev seeds 145000–145049 上记录 WM+SAC planner 的逐步 ensemble disagreement：

- 成功 episode 平均不确定性约 0.020；
- 失败 episode 平均不确定性约 0.027–0.035；
- 不确定性有区分度，但重叠很大。

候选阈值在 final seeds 140000–140049 上评估（50 episodes × 3 seeds）：

| 策略 | mean | success |
|---|---:|---:|
| planner_sac（无回退） | **226.4** | **90%** |
| safe_sac，阈值 0.03 | 223.5 | 89% |
| safe_sac，阈值 0.05 | 219.6 | 89% |

结论：**在 LunarLander 上，safe fallback 没有带来收益**；0.03/0.05 都低于无回退 planner_sac。  
不确定性虽然能部分识别失败，但回退到 SAC 也损失了 planner 的改进；当前最合理的选择是 **Lunar 不做 fallback**（或阈值设为不触发），而不是强行加安全层。

## Stage7.8：更强的 latent diffusion 融合

在 Stage7.5 基础上调整 Q / Imagine / Anchor 权重（s43 探针）：

| variant | nominal |
|---|---:|
| Stage7.5（bc1 / q0.25 / imagine0.1 / anchor0.5） | -189.7 |
| qstrong（bc1 / q1.0 / imagine0.25 / anchor0.1） | -181.4 |
| qonly（bc1 / q1.0 / imagine0 / anchor0） | -185.1 |
| imagine（bc1 / q0.25 / imagine0.5 / anchor0.1） | -180.1 |

探针上 qstrong/imagine 有改善，因此对 `imagine` 做 3 seeds 全量评估：

| task | imagine 3 seeds |
|---|---:|
| nominal | -193.7 |
| mass 1.5 | -300.7 |
| length 0.8 | -169.8 |
| gravity 12 | -408.1 |
| noise 0.05 | -194.0 |
| delay 1 | -198.5 |

结论：

- s43 探针的 -180.1 不能复现到 3 seeds；全量 mean -193.7，反而略差于 Stage7.5 的 -189.7；
- qstrong 只有单 seed，不能作为正式结论；
- 继续加大 Q/Imagine 权重并不能稳定改善；当前瓶颈不是权重，而是 Q/Imagine 梯度与 latent 条件/扩散采样的耦合方式；
- 若继续，应做 **端到端 RSSM+diffusion 联合训练** 或 **在 latent 空间做 value/planning 选择**，而不是继续扫权重。
