# Stage9.9：Paired bootstrap 统计

对已有闭环/审计结果做配对 bootstrap（10,000 次），K=32 相对 K=4 的 episode-level 差异。

## 关键结果

| stage | condition | mean diff | 95% CI |
|---|---|---:|---:|
| 9.7 | diffusion, trust 1.0, g10 | -11.6 | [-49.2, 25.9] |
| 9.7 | diffusion, trust 1.0, g12 | **+80.0** | [46.6, 114.4] |
| 9.7 | diffusion, no trust, g10 | **-329.7** | [-404.2, -255.7] |
| 9.7 | diffusion, no trust, g12 | **-363.3** | [-445.8, -277.2] |
| 9.7 | SAC, trust 1.0, g10 | -3.2 | [-6.6, -0.8] |
| 9.7 | SAC, trust 1.0, g12 | -35.4 | [-46.5, -24.7] |
| 9.7 | SAC, no trust, g10 | -13.3 | [-22.1, -5.6] |
| 9.7 | SAC, no trust, g12 | -26.2 | [-43.1, -11.4] |
| 9.8 | Lunar diffusion, no trust | -60.5 | [-80.1, -42.7] |
| 8.3 | Pendulum closed-loop, g10 | -315.8 | [-388.2, -244.1] |
| 8.3 | Pendulum closed-loop, g12 | -430.6 | [-504.5, -353.1] |
| 8.2 | validation | +0.006 | [-0.824, 0.836] |
| 8.2 | visited nominal | -1.129 | [-2.019, -0.325] |
| 8.2 | visited gravity | +0.705 | [-1.408, 2.817] |

## 解释

- diffusion 无 trust 的 K 退化统计显著，不是 seed 波动；
- trust region 消除了 nominal 的退化（CI 跨 0），gravity 12 甚至让 K=32 显著更好；
- 强 SAC proposal 下退化很小，但 nominal -3.2 / gravity -35.4 仍显著；
- Lunar diffusion 无 trust 也显著退化；
- Stage8.2 只有 3 个 seed 级聚合值，CI 只能作为方向性证据，不是 state-level 置信区间。

## 论文表述

可以写成：

> 候选规模退化的严重程度取决于 proposal 质量和 trust region；在弱 diffusion proposal 且无 trust 时，K=32 的退化统计显著；强 SAC proposal 或 trust region 会显著缩小甚至消除该效应。
