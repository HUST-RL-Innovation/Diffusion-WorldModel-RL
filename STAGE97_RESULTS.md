# Stage9.7：Pendulum proposal × trust-region 2×2

## 方法

固定 Stage5 世界模型/teacher，只改变：

- proposal：diffusion vs SAC + 噪声
- trust region：none vs 1.0
- candidates：K=4 vs 32
- α=0.5，horizon=2
- Pendulum g=10/12，3 seeds × 50 episodes

## 结果（mean return）

| source | trust | K=4 g10 | K=32 g10 | K=4 g12 | K=32 g12 |
|---|---|---:|---:|---:|---:|
| diffusion | none | -325.0 | -654.8 | -464.7 | -828.0 |
| diffusion | 1.0 | -263.3 | -274.8 | -419.7 | -339.7 |
| SAC | none | -171.3 | -184.5 | -215.5 | -241.7 |
| SAC | 1.0 | -167.5 | -170.6 | -192.6 | -228.0 |

## 结论

1. **proposal 质量是主因**：SAC 候选把 mean 从 -325/-465 拉到 -171/-216；K 退化的量级也大幅缩小。
2. **trust region 对弱 diffusion 候选非常关键**：K=32 从 -654.8/-828.0 改善到 -274.8/-339.7；但仍不如 SAC。
3. **SAC + trust 的 K=32 只比 K=4 差一点**（nominal -3.1，gravity -35.4），不存在 diffusion 那种灾难性退化。
4. 因此，候选规模退化是 **proposal 弱 + 无 trust 的交互效应**，不是候选数本身的普遍规律。

## 对机制论文的意义

正确的机制表述应该是：

> 当候选 proposal 质量低、短期评分与长期回报错配、且缺少 trust region 时，扩大候选池会放大错误选择；强 proposal 或 trust region 会显著削弱该效应。

这组 2×2 是把“候选越多越差”从绝对主张修正为条件性主张的关键证据。

## 下一步

- 如果继续机制：在 Lunar 上做同样的 diffusion × trust 2×2，验证边界条件是否跨任务；
- 如果转方法：以 SAC proposal 为主，研究“少量扩散候选”能否在 SAC 基础上带来额外增益，而不是让扩散候选主导。
