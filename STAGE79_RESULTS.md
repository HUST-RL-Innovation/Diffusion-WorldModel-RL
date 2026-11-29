# Stage7.9：latent-space planning

## 方法

```text
RSSM posterior h+z
→ 1 个 latent BC 候选 + 3 个 normalized latent diffusion 候选
→ 每个候选在 RSSM prior 中滚 H=3 步
→ 用预测 reward 打分
→ trust region 0.5（以 latent BC 候选为锚）
→ 执行最优候选，下一步重新规划
```

## 结果（3 seeds × 100 episodes）

| task | latent plan | latent BC | latent diffusion RL | latent diffusion BC |
|---|---:|---:|---:|---:|
| nominal | **-150.3** | -143.5 | -189.7 | -221.6 |
| mass 1.5 | -246.2 | -246.8 | -299.9 | -387.8 |
| length 0.8 | -135.3 | -133.8 | -163.2 | -245.1 |
| gravity 12 | -376.1 | -312.8 | -434.4 | -581.0 |
| noise 0.05 | -149.4 | -144.0 | -190.8 | -221.8 |
| delay 1 | -155.0 | -145.6 | -196.4 | -231.1 |

分 seed（nominal）：s43 -150.7、s44 -151.2、s45 -149.2。

## 结论

- latent planning **明显优于 latent diffusion BC/RL**：nominal 从 -189.7 回到 -150.3；
- 接近 latent BC -143.5，但还没有超过；
- mass 与 latent BC 持平；length/noise/delay 差 1–10 分；gravity 仍差，且 seed 方差大（-226 ~ -596）；
- 说明“RSSM + latent diffusion”要形成闭环，**planning/selection 比继续调 Q/Imagine 权重更有效**；
- 下一步可以在 latent planning 里加 **terminal value** 或 **ensemble latent uncertainty**，而不是继续扫扩散损失权重。
