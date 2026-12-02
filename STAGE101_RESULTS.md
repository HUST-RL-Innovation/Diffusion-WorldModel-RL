# Stage10.1：diffusion prior 用于 TD3+BC 训练

## 方法

把冻结的 Stage5 diffusion policy 作为辅助 BC 先验：

```text
actor_loss = TD3+BC actor loss
           + prior_coef * MSE(actor(obs), diffusion_action(obs))
```

diffusion action 先对全部离线训练 obs 预计算。

## 设置

- Pendulum 离线数据（28,000 transitions）
- TD3+BC，8,000 steps，batch 256
- prior weights：0 / 0.05 / 0.1 / 0.25
- 先在 s43 上做单 seed 筛选
- 100 个 nominal episodes

## 结果（s43）

| prior weight | mean | median |
|---:|---:|---:|
| 0.0 | **-146.0** | -123.8 |
| 0.05 | -151.1 | -123.9 |
| 0.1 | -152.0 | -123.9 |
| 0.25 | -157.0 | -123.9 |

## 结论

- diffusion prior 单调伤害 TD3+BC：-146.0 → -157.0；
- Stage5 diffusion policy 不适合作为 TD3+BC 的辅助先验；
- 原因可能是 diffusion 动作分布与 TD3+BC 的 BC 目标不一致，且 TD3+BC 已经用数据集动作做 BC；
- s43 已经是负趋势，没有扩展 3 seeds。

## 训练阶段路线的判断

- “把 diffusion 作为 actor 的辅助 prior”不成立；
- 如果继续训练阶段，应该尝试：
  1. diffusion 作为 **数据增广生成器**，而不是 actor loss 正则；
  2. 用 diffusion 生成 **合成状态-动作对**，再用世界模型打标签；
  3. 或者把 diffusion 作为离线预训练，再做少量微调，而不是与 TD3+BC 同时训练。

当前证据支持：**diffusion 更适合做离线策略/规划候选，不适合直接正则 TD3+BC actor。**
